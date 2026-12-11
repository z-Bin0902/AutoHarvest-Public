"""Meaningful CPU checks, runnable with the existing torch Python and unittest."""
import unittest
import torch
from autohar_segformer.temporal_attention import TemporalResidual, fused_logits, valid_past_frames


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(20260927)
        self.m = TemporalResidual(channels=8, dimension=8, heads=2, query_size=4, memory_sizes=(4, 2))
        self.current = torch.randn(1, 8, 8, 8)
        self.past = [torch.randn_like(self.current), torch.randn_like(self.current)]
        self.base = torch.randn(1, 4, 8, 8)

    def test_zero_projection_is_exact_baseline(self):
        self.assertTrue(torch.equal(fused_logits(self.m, self.current, self.past, self.base), self.base))

    def test_missing_history_is_exact_baseline(self):
        with torch.no_grad(): self.m.output.weight.fill_(1)
        for memories in ([], self.past[:1]):
            self.assertTrue(torch.equal(fused_logits(self.m, self.current, memories, self.base), self.base))

    def test_training_branch_is_not_dead(self):
        optimizer = torch.optim.AdamW(self.m.parameters(), lr=.001)
        target = torch.zeros((1, 8, 8), dtype=torch.long)
        target[:, :2] = 255
        for step in range(2):
            optimizer.zero_grad()
            out = fused_logits(self.m, self.current, self.past, self.base)
            out.retain_grad()
            loss = torch.nn.functional.cross_entropy(out, target, ignore_index=255)
            loss.backward()
            self.assertEqual(torch.count_nonzero(out.grad[:, :, :2]).item(), 0)
            self.assertGreater(self.m.output.weight.grad.abs().sum().item(), 0)
            if step:
                for layer in (self.m.query, self.m.key, self.m.value):
                    self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            optimizer.step()

    def test_both_history_frames_can_influence_result(self):
        with torch.no_grad(): self.m.output.weight.normal_(std=.1)
        histories = [p.clone().requires_grad_() for p in self.past]
        out = self.m(self.current, histories)
        out.square().mean().backward()
        for h in histories:self.assertGreater(h.grad.abs().sum().item(), 0)

    def test_causal_selector_resets(self):
        def rec(t, seq='s', shape=None):
            return dict(header_ns=int(t*1e9), sequence_id=seq, shape_hw=shape or [1240,1624])
        now=rec(1)
        good=[rec(.8),rec(.9)]
        self.assertEqual([r['header_ns'] for r in valid_past_frames(now,good)],[900000000,800000000])
        for bad in ([rec(.7),rec(.9)],[rec(.8),rec(1.1)],[rec(.8),rec(.9,'other')],
                    [rec(.8),rec(.9,shape=[20,20])],[rec(.9),rec(.8)],[rec(.8),rec(1)]):
            self.assertEqual(valid_past_frames(now,bad),[])

    def test_future_prefix_does_not_enter_model(self):
        with torch.no_grad():self.m.output.weight.normal_(std=.1)
        sequence=[torch.randn_like(self.current) for _ in range(5)]
        def stream(xs):
            return [self.m(x,list(reversed(xs[max(0,i-2):i]))).detach() for i,x in enumerate(xs)]
        original=stream(sequence)
        sequence[4]=torch.randn_like(sequence[4])*50
        changed=stream(sequence)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(original[:4],changed[:4])))


if __name__=='__main__':unittest.main()
