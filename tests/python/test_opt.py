"""从已安装包验证 NSGA-II 的批量回调、整批提交和缓冲区归属。"""

import gc
import threading
import unittest

import industrytslib_rs as its
import numpy as np
from industrytslib_rs import opt


def problem_spec():
    return opt.ProblemSpec(
        variables=[opt.Real(-2., 2.), opt.Real(-2., 2.)],
        directions=['min', 'min'], n_ineq=1, n_eq=0,
    )


def scores(batch):
    x = batch.x
    f = np.column_stack(((x ** 2).sum(axis=1), ((x - 1) ** 2).sum(axis=1)))
    return opt.EvaluationBatch(ids=batch.ids, F=f, G=x.sum(axis=1, keepdims=True) - 1.)


class BatchOptimization(unittest.TestCase):
    def test_joint_callback_matches_reversed_external_scores(self):
        spec = problem_spec()
        solver = opt.NSGA2(population_size=32)
        seen = []
        caller = threading.get_ident()

        def evaluate(batch):
            self.assertEqual(threading.get_ident(), caller)
            self.assertEqual((batch.x.shape, batch.x.dtype), ((32, 2), np.float64))
            self.assertFalse(batch.x.flags.writeable)
            self.assertEqual(len(set(batch.ids)), 32)
            seen.append(batch.x.copy())
            return scores(batch)

        direct = solver.solve(opt.Problem(spec, evaluate_batch=evaluate), budget=320, seed=7)
        self.assertEqual((len(seen), direct.stats.calls, direct.stats.actual_rows), (10, 10, 320))
        self.assertEqual((direct.termination, direct.stats.committed), ('budget', 320))
        self.assertFalse(direct.no_solution)
        with solver.start(spec, budget=320, seed=7) as session:
            while (batch := session.ask()) is not None:
                np.testing.assert_array_equal(batch.x, seen[batch.ids[0].batch])
                response = scores(batch)
                session.tell(opt.EvaluationBatch(batch.ids[::-1], response.F[::-1], response.G[::-1]))
            external = session.result()
        self.assertNotEqual(direct.archive[0].id.run, external.archive[0].id.run)
        for collection in ('population', 'archive', 'final_front'):
            def rows(result):
                return [(r.id.batch, r.id.row, r.x, r.F, r.G, r.H, r.cv)
                        for r in getattr(result, collection)]
            self.assertEqual(rows(direct), rows(external))
        for row in external.archive:
            x, y = row.x
            self.assertEqual(row.cv, 0.)
            self.assertLessEqual(row.G[0], 0.)
            self.assertAlmostEqual(row.F[0], x*x + y*y)
            self.assertAlmostEqual(row.F[1], (x-1)**2 + (y-1)**2)

    def test_bad_batches_do_not_advance_the_population_or_random_stream(self):
        spec = problem_spec()
        solver = opt.NSGA2(8)
        token = its.CancelToken()
        with solver.start(spec, budget=24, seed=13, token=token) as trial, \
                solver.start(spec, budget=24, seed=13) as control:
            initial = trial.ask()
            previous = scores(initial)
            trial.tell(previous)
            control.tell(scores(control.ask()))
            current, foreign = trial.ask(), control.ask()
            with self.assertRaises(its.OptimizationError) as active:
                trial.ask()
            self.assertEqual(active.exception.code, 'in_flight')
            self.assertEqual((active.exception.stage, active.exception.run_id, active.exception.batch_id),
                             ('offspring', current.ids[0].run, current.ids[0].batch))
            good = scores(current)
            bad_f = good.F.copy()
            bad_f[-1, 1] = np.nan
            bad_g = good.G.copy()
            bad_g[-1] = np.inf
            before = token.used_bytes
            for submitted, kind, code in (
                (previous, its.OptimizationError, 'unknown'),
                (scores(foreign), its.OptimizationError, 'unknown'),
                (good._replace(ids=good.ids[:-1] + good.ids[:1]), its.OptimizationError, 'duplicate'),
                (good._replace(ids=good.ids[:-1]), its.ShapeError, 'shape'),
                (good._replace(F=good.F[:, 0]), its.ShapeError, 'shape'),
                (good._replace(F=np.broadcast_to(good.F[:, :1], good.F.shape)), its.ShapeError, 'shape'),
                (good._replace(G=np.broadcast_to(good.G[:1], good.G.shape)), its.ShapeError, 'shape'),
                (good._replace(F=good.F.astype(np.float32)), its.ShapeError, 'invalid_shape'),
                (good._replace(F=bad_f), its.OptimizationError, 'nonfinite'),
                (good._replace(G=bad_g), its.OptimizationError, 'nonfinite'),
                (good._replace(G=None), its.ShapeError, 'invalid_shape'),
                (good._replace(G=good.G[:1]), its.ShapeError, 'shape'),
                (good._replace(H=np.empty((7, 0))), its.ShapeError, 'shape'),
            ):
                with self.subTest(code=code), self.assertRaises(kind) as failure:
                    trial.tell(submitted)
                exc = failure.exception
                self.assertEqual(exc.code, code)
                self.assertEqual((exc.stage, exc.run_id, exc.batch_id),
                                 ('offspring', current.ids[0].run, current.ids[0].batch))
                self.assertEqual((trial.stats.issued, trial.stats.committed, trial.stats.actual_rows),
                                 (16, 8, 8))
                self.assertEqual(token.used_bytes, before)
            trial.tell(good._replace(H=np.empty((8, 0))))
            control.tell(scores(foreign))
            with self.assertRaises(its.OptimizationError) as closed:
                trial.tell(good)
            self.assertEqual(closed.exception.code, 'closed')
            self.assertIsNone(closed.exception.stage)
            self.assertIsNone(getattr(closed.exception, 'batch_id', None))
            np.testing.assert_array_equal(trial.ask().x, control.ask().x)

    def test_integer_precision_choice_dictionary_and_scaled_constraint_diagnostics(self):
        labels = ['低', '高']
        lower = 2**53 + 1
        spec = opt.ProblemSpec(
            [opt.Real(0., 1.), opt.Integer(lower, lower + 6, 2), opt.Binary(), opt.Choice(labels)],
            ['max'], n_ineq=1, n_eq=1, eq_tolerance=[.25], ineq_scale=2., eq_scale=4.,
        )
        solver = opt.NSGA2(4)
        with solver.start(spec, budget=5, seed=1) as session:
            labels.reverse()
            batch = session.ask()
            self.assertEqual(batch.dictionaries, (None, None, None, ('低', '高')))
            for col, dtype in zip(batch.x, (np.float64, np.int64, np.bool_, np.uint64), strict=True):
                self.assertEqual((col.dtype, col.shape), (dtype, (4,)))
                with self.assertRaises(ValueError):
                    col.setflags(write=True)
            self.assertTrue(set(batch.x[1].tolist()) <= {lower + 2*i for i in range(4)})
            self.assertTrue(set(batch.x[3].tolist()) <= {0, 1})
            session.tell(opt.EvaluationBatch(
                batch.ids, np.array([[3.], [1.], [2.], [10.]]),
                np.array([[0.], [-1.], [0.], [2.]]), np.array([[.25], [-.25], [0.], [-1.25]]),
            ))
            self.assertIsNone(session.ask())
            result = session.result()
        self.assertEqual((result.termination, result.remaining), ('remainder', 1))
        self.assertEqual([(r.id, r.F) for r in result.archive], [(batch.ids[0], (3.,))])
        rejected = result.infeasible[0]
        self.assertEqual((rejected.id, rejected.G, rejected.H, rejected.cv),
                         (batch.ids[3], (2.,), (-1.25,), 1.25))
        self.assertEqual(rejected.x, tuple(col[3].item() for col in batch.x))

    def test_broadcast_callback_cannot_commit_a_shared_evaluation(self):
        spec = opt.ProblemSpec([opt.Real(-1., 1.)], ['min'], n_eq=1)
        for field in ('F', 'H'):
            def evaluate(batch):
                score = opt.EvaluationBatch(batch.ids, batch.x.copy(), H=batch.x.copy())
                return score._replace(**{field: np.broadcast_to(batch.x[:1], (4, 1))})

            with self.subTest(field=field), self.assertRaises(its.ShapeError) as failed:
                opt.NSGA2(4).solve(opt.Problem(spec, evaluate), budget=4, seed=17)
            error = failed.exception
            self.assertEqual((error.code, error.field, error.stats.committed), ('shape', field, 0))

    def test_infeasible_duplicates_count_as_events_not_solutions(self):
        spec = opt.ProblemSpec([opt.Integer(11, 11)], ['min'], n_ineq=1)
        solver = opt.NSGA2(4, eliminate_duplicates=False)

        def reject(batch):
            return opt.EvaluationBatch(batch.ids, np.zeros((4, 1)), np.ones((4, 1)))

        result = solver.solve(opt.Problem(spec, reject), budget=8, seed=9)
        self.assertTrue(result.no_solution)
        self.assertFalse(result.archive)
        self.assertEqual((result.stats.issued, result.stats.actual_rows, result.stats.unique), (8, 8, 1))
        self.assertEqual(result.infeasible[0].cv, 1.)

    def test_input_aliases_cannot_change_scores_and_slices_retain_only_their_storage(self):
        token = its.CancelToken()
        spec = opt.ProblemSpec([opt.Real(-1., 1.)], ['min'])
        with opt.NSGA2(4).start(spec, budget=8, seed=8, token=token) as session:
            batch = session.ask()
            retained = batch.x[::2, 0]
            before = retained.copy()
            x_bytes = batch.x.nbytes
            owner = np.array([[-5.], [1.], [2.], [3.]])
            readonly = owner.view()
            readonly.flags.writeable = False
            session.tell(opt.EvaluationBatch(batch.ids, readonly))
            owner.fill(100.)
            batch = session.ask()
            session.tell(opt.EvaluationBatch(batch.ids[::-1], owner[::-1]))
            self.assertIsNone(session.ask())
            result = session.result()
            self.assertEqual(result.archive[0].F, (-5.,))
        self.assertEqual(token.copies['numpy_readonly_alias']['bytes'], owner.nbytes)
        self.assertEqual(token.copies['numpy_strided']['bytes'], owner.nbytes)
        self.assertEqual(token.copies['opt_candidates']['bytes'], 2*x_bytes)
        del result, batch
        gc.collect()
        token.cancel()
        np.testing.assert_array_equal(retained, before)
        self.assertEqual(token.used_bytes, x_bytes)
        del retained
        self.assertEqual(token.used_bytes, 0)

    def test_callback_error_chains_traceback_and_charges_launched_batch_once(self):
        seen = []
        cause = LookupError('模拟外部评价失败')

        def stop(batch):
            seen.append(batch.ids[0])
            if len(seen) == 2:
                raise cause
            return scores(batch)

        with self.assertRaises(its.OptimizationError) as failure:
            opt.NSGA2(8).solve(opt.Problem(problem_spec(), stop), budget=32, seed=7)
        exc = failure.exception
        self.assertIs(exc.__cause__, cause)
        self.assertIsNotNone(cause.__traceback__)
        self.assertEqual((exc.code, exc.stage, exc.run_id, exc.batch_id),
                         ('callback_failed', 'offspring', seen[1].run, 1))
        self.assertEqual((exc.stats.calls, exc.stats.actual_rows, exc.stats.failed,
                          exc.stats.committed, len(seen)), (2, 16, 8, 8, 2))

        def malformed(batch):
            seen.append(batch.ids[0])
            return scores(batch)._replace(ids=batch.ids[:1])

        with self.assertRaises(its.ShapeError) as invalid:
            opt.NSGA2(8).solve(opt.Problem(problem_spec(), malformed), budget=32, seed=7)
        exc = invalid.exception
        self.assertEqual((exc.stage, exc.run_id, exc.batch_id), ('initial', seen[-1].run, 0))
        stats = exc.stats
        self.assertEqual((stats.failed, stats.actual_rows, stats.committed), (8, 8, 0))

    def test_cancel_during_callback_accounts_late_work_without_publishing(self):
        token = its.CancelToken()

        def cancel(batch):
            t = threading.Thread(target=token.cancel)
            t.start()
            t.join()
            return scores(batch)

        with self.assertRaises(its.CancelledError) as interrupted:
            opt.NSGA2(8).solve(opt.Problem(problem_spec(), cancel), budget=16, seed=7, token=token)
        self.assertEqual(interrupted.exception.stage, 'initial')
        stats = interrupted.exception.stats
        self.assertEqual((stats.calls, stats.issued, stats.actual_rows, stats.failed, stats.committed),
                         (1, 8, 8, 0, 0))
        self.assertEqual(token.used_bytes, 0)

        def keyboard(batch):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            opt.NSGA2(8).solve(opt.Problem(problem_spec(), keyboard), budget=16, seed=7)

    def test_cancelled_session_rejects_late_submission_and_does_not_double_charge(self):
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1) as session:
            reply = scores(session.ask())
            session.cancel()
            session.cancel()
            with self.assertRaises(its.CancelledError) as late:
                session.tell(reply)
            exc = late.exception
            self.assertEqual((exc.stage, exc.run_id, exc.batch_id), ('initial', reply.ids[0].run, 0))
            self.assertEqual((exc.stats.calls, exc.stats.actual_rows, exc.stats.failed, exc.stats.committed),
                             (1, 4, 0, 0))
            with self.assertRaises(its.OptimizationError):
                session.tell(reply)
            self.assertEqual((session.stats.calls, session.stats.failed), (1, 0))
            with self.assertRaises(its.CancelledError):
                session.ask()
            with self.assertRaises(its.CancelledError):
                session.result()
        self.assertEqual((session.stats.issued, session.stats.committed, session.stats.actual_rows), (4, 0, 4))

    def test_invalid_late_ids_do_not_consume_the_first_valid_reply(self):
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1) as session:
            reply = scores(session.ask())
            session.cancel()
            with self.assertRaises(its.CancelledError) as invalid:
                session.tell(reply._replace(ids=reply.ids[:1] * 4))
            self.assertEqual((invalid.exception.stats.calls, session.stats.actual_rows), (0, 0))
            with self.assertRaises(its.CancelledError) as late:
                session.tell(reply)
            exc = late.exception
            self.assertEqual((exc.run_id, exc.batch_id, exc.stage), (reply.ids[0].run, 0, 'initial'))
            self.assertEqual((exc.stats.calls, exc.stats.actual_rows, exc.stats.failed, exc.stats.committed),
                             (1, 4, 0, 0))
            with self.assertRaises(its.OptimizationError) as repeated:
                session.tell(reply)
            self.assertEqual((repeated.exception.code, repeated.exception.batch_id), ('closed', None))
            self.assertEqual((session.stats.calls, session.stats.actual_rows, session.stats.committed), (1, 4, 0))

    def test_cancel_before_next_ask_does_not_blame_the_committed_batch(self):
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1) as session:
            batch = session.ask()
            session.tell(scores(batch))
            session.cancel()
            with self.assertRaises(its.CancelledError) as stopped:
                session.ask()
            exc = stopped.exception
            self.assertEqual((exc.run_id, exc.stats.committed), (batch.ids[0].run, 4))
            self.assertIsNone(exc.stage)
            self.assertIsNone(getattr(exc, 'batch_id', None))

    def test_unfinished_context_exit_cancels_and_releases_workspaces(self):
        token = its.CancelToken()
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1, token=token) as session:
            session.ask()
            with self.assertRaises(its.OptimizationError):
                session.result()
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual((session.stats.issued, session.stats.committed), (4, 0))
        with self.assertRaises(its.CancelledError):
            session.ask()

    def test_early_exit_only_accounts_one_valid_outstanding_batch(self):
        token = its.CancelToken()
        with opt.NSGA2(4).start(problem_spec(), budget=12, seed=1, token=token) as session:
            session.tell(scores(session.ask()))
            reply = scores(session.ask())
            active = token.used_bytes
        self.assertLess(token.used_bytes, active)
        self.assertEqual((session.stats.issued, session.stats.committed), (8, 4))
        with self.assertRaises(its.OptimizationError) as duplicate:
            session.tell(reply._replace(ids=reply.ids[:1] * 4))
        self.assertEqual(duplicate.exception.code, 'duplicate')
        with self.assertRaises(its.IndustryTSError) as bad:
            session.tell(reply._replace(G=np.full_like(reply.G, np.nan)))
        self.assertEqual(bad.exception.code, 'nonfinite')
        self.assertEqual((session.stats.calls, session.stats.actual_rows), (1, 4))
        with self.assertRaises(its.CancelledError) as late:
            session.tell(reply._replace(ids=reply.ids[::-1], F=reply.F[::-1], G=reply.G[::-1]))
        exc = late.exception
        self.assertEqual((exc.run_id, exc.batch_id, exc.stage), (reply.ids[0].run, 1, 'offspring'))
        self.assertEqual((exc.stats.calls, exc.stats.actual_rows, exc.stats.committed), (2, 8, 4))
        with self.assertRaises(its.OptimizationError) as repeated:
            session.tell(reply)
        self.assertEqual(repeated.exception.code, 'closed')
        self.assertEqual((session.stats.calls, session.stats.actual_rows, session.stats.completed), (2, 8, 4))
        del reply, exc, late, duplicate, bad, repeated
        gc.collect()
        self.assertEqual(token.used_bytes, 0)

    def test_dropping_outstanding_ids_releases_the_closed_batch(self):
        token = its.CancelToken()
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1, token=token) as session:
            ids = session.ask().ids
        self.assertGreater(token.used_bytes, 0)
        del ids
        self.assertEqual((token.used_bytes, session.stats.calls), (0, 0))

    def test_late_batch_after_deadline_keeps_timeout_on_context_exit(self):
        token = its.CancelToken(timeout_ms=500)
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1, token=token) as session:
            reply = scores(session.ask())
            threading.Event().wait(.51)
        session.cancel()
        with self.assertRaises(its.TimeoutError) as late:
            session.tell(reply)
        self.assertEqual((late.exception.code, late.exception.batch_id), ('deadline_exceeded', 0))
        self.assertEqual((session.stats.calls, session.stats.actual_rows, session.stats.committed), (1, 4, 0))

    def test_cancel_cannot_replace_a_timeout_observed_on_an_invalid_reply(self):
        token = its.CancelToken(timeout_ms=500)
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1, token=token) as session:
            reply = scores(session.ask())
            threading.Event().wait(.51)
            with self.assertRaises(its.TimeoutError):
                session.tell(reply._replace(ids=reply.ids[:1] * 4))
            session.cancel()
            with self.assertRaises(its.TimeoutError) as late:
                session.tell(reply)
            self.assertEqual((late.exception.batch_id, late.exception.stats.actual_rows), (0, 4))
            self.assertEqual((session.stats.calls, session.stats.committed), (1, 0))

    def test_timeout_seen_by_ask_or_result_survives_cancel_and_late_accounting(self):
        for first in ('ask', 'result'):
            with self.subTest(first=first):
                token = its.CancelToken(timeout_ms=500)
                with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1, token=token) as session:
                    reply = scores(session.ask())
                    threading.Event().wait(.51)
                    with self.assertRaises(its.TimeoutError) as observed:
                        getattr(session, first)()
                    self.assertEqual(observed.exception.stats.calls, 0)
                    session.cancel()
                    with self.assertRaises(its.TimeoutError) as late:
                        session.tell(reply)
                    e = late.exception
                    self.assertEqual((e.run_id, e.batch_id, e.stage), (reply.ids[0].run, 0, 'initial'))
                    self.assertEqual((e.stats.calls, e.stats.actual_rows, e.stats.committed), (1, 4, 0))
                    with self.assertRaises(its.OptimizationError) as duplicate:
                        session.tell(reply)
                    self.assertEqual((duplicate.exception.code, session.stats.actual_rows), ('closed', 4))

    def test_closed_observers_keep_stats_but_only_live_batch_identity(self):
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1) as session:
            reply = scores(session.ask())
            run = reply.ids[0].run
        for identity in [(0, 'initial'), (None, None)]:
            if identity[0] is None:
                del reply
            for observe in (session.ask, session.result):
                with self.assertRaises(its.CancelledError) as caught:
                    observe()
                e = caught.exception
                self.assertEqual((e.batch_id, e.stage), identity)
                self.assertEqual((e.run_id, e.stats.issued, e.stats.committed), (run, 4, 0))

    def test_expired_late_batch_does_not_label_an_earlier_reply(self):
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1) as session:
            old = scores(session.ask())
            session.tell(old)
            ids = session.ask().ids
        del ids
        with self.assertRaises(its.OptimizationError) as caught:
            session.tell(old)
        e = caught.exception
        self.assertEqual((e.code, e.batch_id, e.stage), ('closed', None, None))
        self.assertEqual((e.stats.calls, e.stats.actual_rows, e.stats.committed), (1, 4, 4))

    def test_one_retained_event_only_holds_one_identity_and_the_shared_slot(self):
        def retained(population):
            token = its.CancelToken()
            with opt.NSGA2(population).start(problem_spec(), budget=population, seed=1, token=token) as session:
                reply = scores(session.ask())
                session.tell(reply)
                self.assertIsNone(session.ask())
            whole = token.used_bytes
            event = reply.ids[0]
            del reply
            one = token.used_bytes
            self.assertGreater(one, 0)
            self.assertLess(one, whole)
            del event
            self.assertEqual(token.used_bytes, 0)
            return one

        self.assertEqual(retained(4), retained(128))

    def test_choice_uniqueness_scratch_is_charged_only_during_validation(self):
        labels = tuple(f'{n:05d}' for n in range(100_000))
        spec = opt.ProblemSpec(variables=(opt.Choice(labels),), directions=['min'])
        solver = opt.NSGA2(4)
        tight = its.CancelToken(memory_bytes=3_000_000)
        with self.assertRaises(its.IndustryTSError) as caught:
            solver.start(spec, budget=4, seed=1, token=tight)
        self.assertEqual((caught.exception.code, tight.used_bytes), ('resource_exhausted', 0))
        token = its.CancelToken(memory_bytes=4_000_000)
        with solver.start(spec, budget=4, seed=1, token=token):
            self.assertGreaterEqual(token.peak_bytes, 3_700_000)
            self.assertLess(token.used_bytes, 3_000_000)
        self.assertEqual(token.used_bytes, 0)
        duplicate = opt.ProblemSpec(variables=(opt.Choice(labels[:-1] + labels[:1]),), directions=['min'])
        token = its.CancelToken(memory_bytes=4_000_000)
        with self.assertRaises(its.IndustryTSError) as invalid:
            solver.start(duplicate, budget=4, seed=1, token=token)
        self.assertEqual((invalid.exception.code, token.used_bytes), ('invalid_domain', 0))

    def test_retained_slice_consumes_next_request_quota_until_released(self):
        spec = problem_spec()
        solver = opt.NSGA2(8)

        def run(token):
            with solver.start(spec, budget=8, seed=17, token=token) as session:
                batch = session.ask()
                session.tell(scores(batch))
                self.assertIsNone(session.ask())
                self.assertEqual(session.result().stats.committed, 8)
                return batch.x[:1]

        probe = its.CancelToken()
        run(probe)
        token = its.CancelToken(memory_bytes=probe.peak_bytes)
        retained = run(token)
        before = retained.copy()
        with self.assertRaises(its.ResourceError):
            run(token)
        np.testing.assert_array_equal(retained, before)
        del retained
        self.assertEqual(token.used_bytes, 0)
        np.testing.assert_array_equal(run(its.CancelToken(memory_bytes=probe.peak_bytes)), before)

    def test_external_timeout_still_counts_completed_late_rows(self):
        token = its.CancelToken(timeout_ms=500)
        with opt.NSGA2(4).start(problem_spec(), budget=8, seed=1, token=token) as session:
            reply = scores(session.ask())
            threading.Event().wait(.51)
            with self.assertRaises(its.TimeoutError) as timeout:
                session.tell(reply)
            self.assertEqual(timeout.exception.code, 'deadline_exceeded')
            self.assertEqual((timeout.exception.stats.actual_rows, session.stats.committed), (4, 0))
            self.assertGreaterEqual(session.stats.evaluation_ns, 500_000_000)
            with self.assertRaises(its.TimeoutError):
                session.ask()

    def test_admission_before_callback_and_unbounded_counts(self):
        solver = opt.NSGA2(8)
        for token, kind in ((its.CancelToken(timeout_ms=0), its.TimeoutError),
                            (its.CancelToken(memory_bytes=1), its.ResourceError)):
            with self.assertRaises(kind):
                solver.solve(opt.Problem(problem_spec(), self.fail), budget=8, seed=7, token=token)
            self.assertEqual((token.used_bytes, token.copies), (0, {}))
        with self.assertRaises(its.ConfigurationError):
            solver.start(problem_spec(), budget=8, seed=7, copy=False)
        with self.assertRaises(its.ResourceError):
            solver.start(opt.ProblemSpec([opt.Real(0., 1.)], ['min'], n_eq=2**62), budget=8, seed=7)
        with self.assertRaises(its.ConfigurationError):
            solver.start(opt.ProblemSpec([opt.Real(0., 2**53 + 1)], ['min']), budget=8, seed=7)
        with self.assertRaises(its.OptimizationError):
            solver.start(opt.ProblemSpec([opt.Integer(0, 4, 0)], ['min']), budget=8, seed=7)


if __name__ == '__main__':
    unittest.main()
