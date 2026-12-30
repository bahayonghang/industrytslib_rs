use crate::{
    AskTell, Individual, Problem, ProblemSpec, Proposals, Ranked, Report, Result, RunContext,
    operators::survivor_rows,
};

/// 本地 SplitMix64 流。每批只在完整提交时推进会话持有的状态。
#[derive(Clone, Copy, Debug)]
pub struct Random(pub(crate) u64);
impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
    pub fn below(&mut self, count: std::num::NonZeroU64) -> u64 {
        let n = count.get();
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return x % n;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveDedup {
    None,
    InputAndObjectives,
    Objectives,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Earlier,
    Later,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub budget: usize,
    pub seed: u64,
    /// 固定日程预检整数批；动态日程在停止时拒绝仍有余量的运行。
    pub exact: bool,
    pub micro_batch: usize,
    /// 0 关闭复用。启用时按先进先出淘汰，只引用本会话的已提交事件。
    pub cache_capacity: usize,
    /// None 保留完整档案；容量不足时按拥挤距离截断。
    pub archive_capacity: Option<usize>,
    pub archive_dedup: ArchiveDedup,
    pub archive_tie: Order,
    pub infeasible_capacity: usize,
    pub terminate: Option<fn(&Report) -> bool>,
}
impl Config {
    pub fn new(budget: usize, seed: u64) -> Self {
        Self {
            budget,
            seed,
            exact: false,
            micro_batch: usize::MAX,
            cache_capacity: 0,
            archive_capacity: None,
            archive_dedup: ArchiveDedup::InputAndObjectives,
            archive_tie: Order::Later,
            infeasible_capacity: 10,
            terminate: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Schedule {
    pub initial: usize,
    pub offspring: usize,
    pub population: usize,
}

pub(crate) fn invalid_size() -> crate::Error {
    crate::error(
        "invalid_size",
        "config",
        "批次、预算、种群和档案容量必须为正",
    )
}

impl Schedule {
    pub(crate) fn check_sizes(&self, budget: usize) -> Result<()> {
        if [budget, self.initial, self.offspring, self.population].contains(&0) {
            return Err(invalid_size());
        }
        Ok(())
    }

    /// 初代可与种群规模不同；扣除初代后，剩余额度必须恰好覆盖整数批后代。
    pub fn check_exact(&self, budget: usize) -> Result<()> {
        self.check_sizes(budget)?;
        if budget < self.initial || !(budget - self.initial).is_multiple_of(self.offspring) {
            return Err(crate::error(
                "budget",
                "budget",
                "精确预算必须覆盖初代和整数批后代",
            ));
        }
        Ok(())
    }
}

/// 一次完整提议的规模。population 为零时只维护事件与档案，不执行种群选择。
#[derive(Debug, Clone, Copy)]
pub struct BatchPlan {
    pub count: usize,
    pub population: usize,
}

/// 动态日程只读取最近一次完整提交的状态；返回 None 自主停止。
pub enum Iteration<S> {
    Fixed(Schedule),
    Dynamic(fn(&S, &Report) -> Result<Option<BatchPlan>>),
}

pub struct Search<'a> {
    pub spec: &'a ProblemSpec,
    pub report: &'a Report,
    pub count: usize,
    pub context: &'a RunContext,
}

/// 求解器只控制提议与生存，不能直接写入事件、预算或可行档案。
/// Clone 必须生成独立的搜索状态，不能通过内部可变性提前提交一代。
pub trait Solver: Clone + Sized {
    /// 会话接管、各代共享的只读配置堆内存。无堆配置的求解器不占用此项。
    fn retained_bytes(&self) -> usize {
        0
    }
    /// 仅当求解器持有完整可恢复的状态时声明版本指纹，外部未声明的扩展不能精确续跑。
    fn checkpoint_version(&self) -> Option<String> {
        None
    }
    /// 固定日程实现 setup；动态求解器改为实现 iteration，无需虚构初代或种群。
    fn setup(&self, _spec: &ProblemSpec) -> Result<Schedule> {
        Err(crate::error(
            "unsupported",
            "schedule",
            "未声明固定求解日程",
        ))
    }
    fn iteration(&self, spec: &ProblemSpec) -> Result<Iteration<Self>> {
        self.setup(spec).map(Iteration::Fixed)
    }
    fn propose(&mut self, state: Search<'_>, rng: &mut Random) -> Result<Proposals>;
    fn survive(
        &mut self,
        _spec: &ProblemSpec,
        _pool: &[Individual],
        order: &[Ranked],
        limit: usize,
        _rng: &mut Random,
    ) -> Result<Vec<usize>> {
        Ok(survivor_rows(order, limit))
    }
    fn start(
        self,
        spec: ProblemSpec,
        config: Config,
        context: RunContext,
    ) -> Result<AskTell<Self>> {
        AskTell::new(self, std::borrow::Cow::Owned(spec), config, context, None)
    }
    /// 接管同一请求为求解器输入或问题规格预留的许可。按实际保留容量补差或释放余额。
    fn start_reserved(
        self,
        spec: ProblemSpec,
        config: Config,
        context: RunContext,
        inputs: its_core::MemoryPermit,
    ) -> Result<AskTell<Self>> {
        AskTell::new(
            self,
            std::borrow::Cow::Owned(spec),
            config,
            context,
            Some(inputs),
        )
    }
    fn solve(
        self,
        problem: &mut impl Problem,
        config: Config,
        context: RunContext,
    ) -> Result<Report> {
        let mut session = AskTell::new(
            self,
            std::borrow::Cow::Borrowed(problem.spec()),
            config,
            context,
            None,
        )?;
        session.drive(problem)?;
        Ok(session.into_report())
    }
}
