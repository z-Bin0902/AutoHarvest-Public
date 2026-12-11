import unittest
import numpy as np
import torch

from autohar_segformer.efficientsam3_finetune import masked_loss,target_at_size

class PartialHumanLabels(unittest.TestCase):
    def test_unknown_logits_have_zero_gradient_and_no_effect_on_loss(self):
        logits=torch.tensor([[[[2.,5.]],[[0.,-5.]],[[0.,3.]],[[0.,1.]]]],requires_grad=True)
        target=torch.tensor([[[0,255]]])
        loss=masked_loss(logits,target)
        changed=logits.detach().clone(); changed[:,:,:,1]=torch.tensor([100.,-100.,50.,-50.]).view(1,4,1)
        self.assertTrue(torch.equal(loss.detach(),masked_loss(changed,target)))
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[:,:,:,1]).item(),0)
        self.assertGreater(torch.count_nonzero(logits.grad[:,:,:,0]).item(),0)

    def test_rice_class_zero_is_supervised(self):
        right=torch.tensor([[[[8.]],[[0.]],[[0.]],[[0.]]]])
        wrong=torch.tensor([[[[0.]],[[0.]],[[0.]],[[8.]]]])
        target=torch.zeros((1,1,1),dtype=torch.long)
        self.assertLess(masked_loss(right,target).item(),masked_loss(wrong,target).item())

    def test_resize_preserves_known_ids_and_ignores_only_unknown(self):
        mask=np.array([[0,1],[2,65535]],dtype=np.uint16)
        target=target_at_size(mask,(4,4),device='cpu')
        self.assertEqual(set(target.unique().tolist()),{0,1,2,255})
        self.assertEqual(target[0,0,0].item(),0)
        self.assertEqual(target[0,-1,-1].item(),255)

    def test_all_unknown_is_not_a_training_example(self):
        with self.assertRaisesRegex(ValueError,'no human-labelled'):
            masked_loss(torch.zeros((1,4,2,2)),torch.full((1,2,2),255))

if __name__=='__main__': unittest.main()
