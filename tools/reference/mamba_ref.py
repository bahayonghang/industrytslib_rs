"""纯 PyTorch CPU 参考实现：对齐 state-spaces/mamba 9beb79e7 的 Mamba 与 selective_scan_ref。"""

from contextlib import contextmanager
import importlib.machinery
import math
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

PINNED_MAMBA_SSM_REV = '9beb79e76dcb109d99e82ffe9a7e3d89af17740c'


def _require_cpu(tensor: torch.Tensor, label: str) -> None:
    if tensor.device.type != 'cpu':
        raise RuntimeError(f'Plan A 仅支持 CPU 参考路径，拒绝非 CPU 张量：{label} ({tensor.device})')


def selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
    initial_state: torch.Tensor | None = None,
    return_step_states: bool = False,
):
    """按 state-spaces/mamba selective_scan_ref 逐式递推；保持 initial_state 可微且不原地修改。"""
    _require_cpu(u, 'u')
    _require_cpu(delta, 'delta')
    _require_cpu(A, 'A')
    _require_cpu(B, 'B')
    _require_cpu(C, 'C')
    if D is not None:
        _require_cpu(D, 'D')
    if z is not None:
        _require_cpu(z, 'z')
    if delta_bias is not None:
        _require_cpu(delta_bias, 'delta_bias')
    if initial_state is not None:
        _require_cpu(initial_state, 'initial_state')

    dtype_in = u.dtype
    u_f = u.float()
    delta_f = delta.float()
    if delta_bias is not None:
        delta_f = delta_f + delta_bias[..., None].float()
    if delta_softplus:
        delta_f = F.softplus(delta_f)

    a_f = A.float()
    b_f = B.float()
    c_f = C.float()
    batch, dim, dstate = u_f.shape[0], a_f.shape[0], a_f.shape[1]
    if u_f.shape[1] != dim:
        raise ValueError(f'u 通道维不匹配：期望 {dim}，实得 {u_f.shape[1]}')

    if initial_state is None:
        x = a_f.new_zeros((batch, dim, dstate))
    else:
        if tuple(initial_state.shape) != (batch, dim, dstate):
            raise ValueError(
                f'initial_state 形状不匹配：期望 {(batch, dim, dstate)}，实得 {tuple(initial_state.shape)}'
            )
        x = initial_state.float()

    delta_a = torch.exp(torch.einsum('bdl,dn->bdln', delta_f, a_f))
    if b_f.dim() == 2:
        delta_b_u = torch.einsum('bdl,dn,bdl->bdln', delta_f, b_f, u_f)
    elif b_f.dim() == 3:
        delta_b_u = torch.einsum('bdl,bnl,bdl->bdln', delta_f, b_f, u_f)
    elif b_f.dim() == 4:
        b_rep = b_f.repeat_interleave(dim // b_f.shape[1], dim=1)
        delta_b_u = torch.einsum('bdl,bdnl,bdl->bdln', delta_f, b_rep, u_f)
    else:
        raise ValueError(f'不支持的 B 维度：{b_f.dim()}')

    if c_f.dim() == 4:
        c_rep = c_f.repeat_interleave(dim // c_f.shape[1], dim=1)
    else:
        c_rep = c_f

    ys = []
    step_states = []
    last_state = x
    seq_len = u_f.shape[2]
    for idx in range(seq_len):
        x = delta_a[:, :, idx] * x + delta_b_u[:, :, idx]
        if c_rep.dim() == 2:
            y_t = torch.einsum('bdn,dn->bd', x, c_rep)
        elif c_rep.dim() == 3:
            y_t = torch.einsum('bdn,bn->bd', x, c_rep[:, :, idx])
        else:
            y_t = torch.einsum('bdn,bdn->bd', x, c_rep[:, :, :, idx])
        if return_step_states:
            step_states.append(x)
        if idx == seq_len - 1:
            last_state = x
        ys.append(y_t)

    if seq_len == 0:
        y = u_f.new_empty((batch, dim, 0))
    else:
        y = torch.stack(ys, dim=2)
    out = y if D is None else y + u_f * D.float().unsqueeze(1)
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(dtype=dtype_in)

    if return_step_states:
        st = torch.stack(step_states, dim=2) if seq_len > 0 else u_f.new_empty((batch, dim, 0, dstate))
        if return_last_state:
            return out, last_state, st
        return out, st
    if return_last_state:
        return out, last_state
    return out


class Mamba(nn.Module):
    """对齐 state-spaces/mamba 9beb79e7 mamba_simple.Mamba 参数键名、形状与离散化的纯 CPU 参考。"""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str | int = 'auto',
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = 'random',
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
        use_fast_path: bool = True,
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        if device is not None and torch.device(device).type != 'cpu':
            raise RuntimeError(f'Plan A 仅支持 CPU 参考路径，拒绝 device={device}')
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == 'auto' else int(dt_rank)
        # 显式固定为纯 PyTorch 参考路径，不调用 CUDA fused kernel。
        self.requested_use_fast_path = bool(use_fast_path)
        self.use_fast_path = False
        self.layer_idx = layer_idx
        self.activation = 'silu'
        self.act = nn.SiLU()

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            **factory_kwargs,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        dt_init_std = (self.dt_rank ** -0.5) * dt_scale
        if dt_init == 'constant':
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f'不支持的 dt_init：{dt_init}')

        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device)
        a_mat = a_init.unsqueeze(0).repeat(self.d_inner, 1).contiguous()
        self.A_log = nn.Parameter(torch.log(a_mat))
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def _project_xz(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _require_cpu(hidden_states, 'hidden_states')
        batch, seqlen, dim = hidden_states.shape
        if dim != self.d_model:
            raise ValueError(f'hidden_states 末维不匹配：期望 {self.d_model}，实得 {dim}')
        flat = hidden_states.reshape(batch * seqlen, dim)
        xz = F.linear(flat, self.in_proj.weight, self.in_proj.bias)
        xz = xz.reshape(batch, seqlen, self.d_inner * 2).transpose(1, 2)
        return xz.chunk(2, dim=1)

    def _scan_from_conv(
        self,
        x_act: torch.Tensor,
        z: torch.Tensor,
        ssm_state: torch.Tensor | None = None,
        return_last_state: bool = False,
        return_step_states: bool = False,
    ):
        batch, d_inner, seqlen = x_act.shape
        x_dbl = self.x_proj(x_act.transpose(1, 2).reshape(batch * seqlen, d_inner))
        dt_raw, b_raw, c_raw = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt_raw, self.dt_proj.weight).reshape(batch, seqlen, self.d_inner).transpose(1, 2)
        b_mat = b_raw.reshape(batch, seqlen, self.d_state).transpose(1, 2).contiguous()
        c_mat = c_raw.reshape(batch, seqlen, self.d_state).transpose(1, 2).contiguous()
        a_mat = -torch.exp(self.A_log.float())
        res = selective_scan_ref(
            x_act,
            dt,
            a_mat,
            b_mat,
            c_mat,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=return_last_state,
            initial_state=ssm_state,
            return_step_states=return_step_states,
        )
        if return_step_states and return_last_state:
            y, last_state, step_states = res
            return self.out_proj(y.transpose(1, 2)), last_state, step_states
        if return_last_state:
            y, last_state = res
            return self.out_proj(y.transpose(1, 2)), last_state
        if return_step_states:
            y, step_states = res
            return self.out_proj(y.transpose(1, 2)), step_states
        return self.out_proj(res.transpose(1, 2))

    def forward(self, hidden_states: torch.Tensor, inference_params=None) -> torch.Tensor:
        if inference_params is not None:
            raise ValueError('Mamba CPU 参考 forward 不支持隐式 inference_params 缓存；请显式调用 forward_with_state 或 step')
        seqlen = hidden_states.shape[1]
        x, z = self._project_xz(hidden_states)
        x_act = self.act(self.conv1d(x)[..., :seqlen])
        return self._scan_from_conv(x_act, z)

    def forward_with_state(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        ssm_state: torch.Tensor | None = None,
        return_step_states: bool = False,
    ):
        """显式输入/输出 conv_state 与 ssm_state 的可微参考前向，用于整段与分块严格对齐。"""
        batch, seqlen, _dim = hidden_states.shape
        x, z = self._project_xz(hidden_states)
        if conv_state is None:
            x_cat = F.pad(x, (self.d_conv - 1, 0))
        else:
            _require_cpu(conv_state, 'conv_state')
            expected = (batch, self.d_inner, self.d_conv)
            if tuple(conv_state.shape) != expected:
                raise ValueError(f'conv_state 形状不匹配：期望 {expected}，实得 {tuple(conv_state.shape)}')
            x_cat = torch.cat([conv_state[:, :, 1:], x], dim=-1) if self.d_conv > 1 else x
        new_conv_state = x_cat[:, :, -self.d_conv :]
        x_act = self.act(F.conv1d(x_cat, self.conv1d.weight, self.conv1d.bias, groups=self.d_inner))
        if x_act.shape[-1] != seqlen:
            raise RuntimeError(f'因果卷积输出长度异常：期望 {seqlen}，实得 {x_act.shape[-1]}')
        if return_step_states:
            out, new_ssm_state, step_states = self._scan_from_conv(
                x_act, z, ssm_state=ssm_state, return_last_state=True, return_step_states=True
            )
            return out, new_conv_state, new_ssm_state, step_states
        out, new_ssm_state = self._scan_from_conv(
            x_act, z, ssm_state=ssm_state, return_last_state=True, return_step_states=False
        )
        return out, new_conv_state, new_ssm_state

    def step(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """单步（L=1）纯函数递推，对齐 mamba_simple.Mamba.step 数学公式。"""
        _require_cpu(hidden_states, 'hidden_states')
        _require_cpu(conv_state, 'conv_state')
        _require_cpu(ssm_state, 'ssm_state')
        if hidden_states.shape[1] != 1:
            raise ValueError(f'step 仅支持 seqlen=1，实得 {hidden_states.shape[1]}')
        dtype = hidden_states.dtype
        xz = self.in_proj(hidden_states.squeeze(1))
        x, z = xz.chunk(2, dim=-1)

        if self.d_conv > 1:
            new_conv_state = torch.cat([conv_state[:, :, 1:], x.unsqueeze(-1)], dim=-1)
        else:
            new_conv_state = x.unsqueeze(-1)
        weight = self.conv1d.weight.squeeze(1)
        x_conv = torch.sum(new_conv_state * weight, dim=-1)
        if self.conv1d.bias is not None:
            x_conv = x_conv + self.conv1d.bias
        x_act = self.act(x_conv).to(dtype=dtype)

        x_db = self.x_proj(x_act)
        dt_raw, b_vec, c_vec = torch.split(x_db, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt_raw, self.dt_proj.weight)
        dt = F.softplus(dt + self.dt_proj.bias.to(dtype=dt.dtype))
        a_mat = -torch.exp(self.A_log.float())
        d_a = torch.exp(torch.einsum('bd,dn->bdn', dt.float(), a_mat))
        d_b = torch.einsum('bd,bn->bdn', dt.float(), b_vec.float())
        new_ssm_state = ssm_state.float() * d_a + x_act.float().unsqueeze(-1) * d_b
        y = torch.einsum('bdn,bn->bd', new_ssm_state.to(dtype=dtype), c_vec.to(dtype=dtype))
        y = y + self.D.to(dtype=dtype) * x_act
        y = y * self.act(z)
        out = self.out_proj(y).unsqueeze(1)
        return out, new_conv_state, new_ssm_state.to(dtype=ssm_state.dtype)


@contextmanager
def install_mamba_ssm_cpu_ref():
    """临时注入只读纯 PyTorch mamba_ssm 垫片模块，退出时完整还原 sys.modules。"""
    names = (
        'mamba_ssm',
        'mamba_ssm.modules',
        'mamba_ssm.modules.mamba_simple',
        'mamba_ssm.ops',
        'mamba_ssm.ops.selective_scan_interface',
    )
    saved = {name: sys.modules.get(name) for name in names}

    pkg = types.ModuleType('mamba_ssm')
    pkg.__path__ = []
    pkg.__spec__ = importlib.machinery.ModuleSpec('mamba_ssm', loader=None, is_package=True)
    pkg.__version__ = f'0.0.0-cpu-ref-{PINNED_MAMBA_SSM_REV[:8]}'
    pkg.Mamba = Mamba

    modules_pkg = types.ModuleType('mamba_ssm.modules')
    modules_pkg.__path__ = []
    modules_pkg.__spec__ = importlib.machinery.ModuleSpec('mamba_ssm.modules', loader=None, is_package=True)
    mamba_simple_mod = types.ModuleType('mamba_ssm.modules.mamba_simple')
    mamba_simple_mod.__spec__ = importlib.machinery.ModuleSpec('mamba_ssm.modules.mamba_simple', loader=None)
    mamba_simple_mod.Mamba = Mamba
    modules_pkg.mamba_simple = mamba_simple_mod

    ops_pkg = types.ModuleType('mamba_ssm.ops')
    ops_pkg.__path__ = []
    ops_pkg.__spec__ = importlib.machinery.ModuleSpec('mamba_ssm.ops', loader=None, is_package=True)
    scan_mod = types.ModuleType('mamba_ssm.ops.selective_scan_interface')
    scan_mod.__spec__ = importlib.machinery.ModuleSpec('mamba_ssm.ops.selective_scan_interface', loader=None)
    scan_mod.selective_scan_ref = selective_scan_ref
    scan_mod.selective_scan_fn = selective_scan_ref
    ops_pkg.selective_scan_interface = scan_mod

    pkg.modules = modules_pkg
    pkg.ops = ops_pkg

    sys.modules['mamba_ssm'] = pkg
    sys.modules['mamba_ssm.modules'] = modules_pkg
    sys.modules['mamba_ssm.modules.mamba_simple'] = mamba_simple_mod
    sys.modules['mamba_ssm.ops'] = ops_pkg
    sys.modules['mamba_ssm.ops.selective_scan_interface'] = scan_mod
    try:
        yield
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
