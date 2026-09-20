import unittest
from src.quantize import round_away, quantize_value, predict_int

class TestQuantization(unittest.TestCase):
    def test_round_and_saturate(self):
        self.assertEqual([round_away(v) for v in [-1.5,-0.5,0.5,1.5]],[-2,-1,1,2])
        self.assertEqual(quantize_value(1000,0.1),127)
        self.assertEqual(quantize_value(-1000,0.1),-127)
        with self.assertRaises(ValueError): quantize_value(1,0)

    def test_integer_logits_rescale(self):
        model={'weights':[[1]+[0]*11,[2]+[0]*11]+[[0]*12 for _ in range(4)],
               'biases':[0]*6,'input_scale':0.1,'weight_scales':[3,1,1,1,1,1]}
        self.assertEqual(predict_int([1]+[0]*11,model),0)
