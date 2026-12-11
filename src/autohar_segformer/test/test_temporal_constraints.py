"""Focused CPU checks for protection, supervised support, and causal JS warp."""
import unittest
import numpy as np
import torch
from torch import nn
from autohar_segformer.temporal_constraints import (
    constrained_probabilities, weighted_active_ce, masked_kl, masked_js,
    warp_probabilities, js_support)
from autohar_segformer.images import ImageGeometry, restore_probabilities

class FixedResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([3., -3., .5, 1.]).reshape(1,4,1,1))
    def forward(self, current, histories):
        return self.raw.expand(current.shape[0],4,2,3)

class ConstraintTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_exact_protection_and_nonsquare_restoration(self):
        model=FixedResidual()
        feature=torch.zeros(1,8,2,3)
        logits=torch.zeros(1,4,2,3,requires_grad=True)
        with torch.no_grad(): logits[0,1,:,0]=10
        p,b,a=constrained_probabilities(model,feature,[feature,feature],logits,output_size=(8,12))
        self.assertTrue(torch.equal(p.permute(0,2,3,1)[~a],b.permute(0,2,3,1)[~a]))
        self.assertGreater((p-b).abs().sum().item(),0)
        g=ImageGeometry(original_h=17,original_w=31,resized_h=6,resized_w=12,top=1,left=0)
        full=restore_probabilities(p[0].permute(1,2,0).detach().numpy(),g)
        fullb=restore_probabilities(b[0].permute(1,2,0).numpy(),g)
        high=fullb.max(-1)>=.9
        self.assertTrue(high.any())
        self.assertTrue(np.array_equal(full[high],fullb[high]))
        # Relative class log-odds change cannot exceed two bounded logits.
        delta=(p.log()[:,:,3,8]-p.log()[:,0:1,3,8])-(b.log()[:,:,3,8]-b.log()[:,0:1,3,8])
        self.assertLessEqual(delta.abs().max().item(),2.000001)
        p[:,0].sum().backward()
        self.assertIsNone(logits.grad)
        self.assertGreater(model.raw.grad.abs().sum().item(),0)
        for history in ([],[feature]):
            fallback,base,_=constrained_probabilities(model,feature,history,logits,output_size=(8,12))
            self.assertTrue(torch.equal(fallback,base))

    def test_ce_ignores_unlabelled_and_protected_with_weight_normalization(self):
        p=torch.full((1,4,1,3),.25,requires_grad=True)
        target=torch.tensor([[[1,255,2]]])
        active=torch.tensor([[[True,True,False]]])
        loss,count=weighted_active_ce(p,target,[1,3,2,1],active)
        self.assertEqual(count,1)
        self.assertAlmostEqual(loss.item(),-np.log(.25),6)
        loss.backward()
        self.assertEqual(p.grad[:,:,:,1:].abs().sum().item(),0)
        self.assertGreater(p.grad[0,1,0,0].abs().item(),0)

    def test_js_symmetric_zero_and_both_inputs_receive_gradients(self):
        x=torch.tensor([[[[1.]],[[0.]],[[.2]],[[.4]]]],requires_grad=True)
        y=torch.tensor([[[[0.]],[[1.]],[[.4]],[[.2]]]],requires_grad=True)
        p,q=x.softmax(1),y.softmax(1)
        mask=torch.ones((1,1,1),dtype=torch.bool)
        loss,count=masked_js(p,q,mask)
        reverse,_=masked_js(q,p,mask)
        same,_=masked_js(p,p,mask)
        self.assertEqual(count,1)
        self.assertTrue(torch.allclose(loss,reverse))
        self.assertLess(same.abs().item(),1e-7)
        loss.backward()
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertGreater(y.grad.abs().sum().item(),0)
        p2=torch.full((1,4,1,1),.25,requires_grad=True)
        q2=p2.clone()
        for function,args in ((masked_js,(p2,q2,~mask)),(masked_kl,(p2,q2,~mask))):
            z,n=function(*args)
            self.assertEqual(n,0)
            self.assertEqual(z.item(),0)
            z.backward(retain_graph=True)

    def test_backward_grid_translation_and_outside_support(self):
        # Current x=1 sees previous x=0 after a one-pixel rightward motion.
        prev=torch.zeros(1,4,3,5)
        prev[:,0]=1
        prev[0,0,:,0]=0
        prev[0,1,:,0]=1
        yy,xx=torch.meshgrid(torch.arange(3),torch.arange(5),indexing='ij')
        grid=torch.stack((2*(xx-1)/4-1,2*yy/2-1),-1).float()[None]
        warped=warp_probabilities(prev,grid)
        self.assertTrue(torch.equal(warped[0,1,:,1],torch.ones(3)))
        self.assertTrue(torch.equal(warped[0,:,:,0],torch.zeros(4,3)))
        valid=(xx>=1)[None]
        current=warped.clone()
        current[:,:,:,0]=.25
        active=torch.ones((1,3,5),dtype=torch.bool)
        target=torch.full((1,3,5),255)
        support=js_support(current,warped,active,active,valid,target)
        self.assertFalse(support[:,:,0].any())
        self.assertTrue(support[:,:,1:].all())

    def test_gt_only_vetoes_support_and_strong_semantic_conflicts_are_excluded(self):
        p=torch.tensor([.95,.02,.02,.01]).reshape(1,4,1,1).expand(1,4,1,4).clone()
        q=p.clone()
        q[:,:,:,1]=torch.tensor([.02,.95,.02,.01]).reshape(1,4,1)
        target=torch.tensor([[[0,255,1,255]]])
        geometry=torch.tensor([[[True,True,True,False]]])
        active=torch.ones((1,1,4),dtype=torch.bool)
        mask=js_support(p,q,active,active,geometry,target)
        self.assertEqual(mask.tolist(),[[[True,False,False,False]]])
        # Once neither branch is active, no useless protected-protected JS.
        self.assertFalse(js_support(p,q,~active,~active,geometry,target).any())

if __name__=='__main__': unittest.main()
