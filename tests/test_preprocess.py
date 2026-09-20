import unittest
from src.preprocess import channel_features

class TestPreprocess(unittest.TestCase):
    def test_fixed_window(self):
        self.assertEqual(channel_features([2.0]*128),[2.0,0.0])
        self.assertAlmostEqual(channel_features([0.0,2.0]*64)[1],1.0)
        with self.assertRaises(ValueError): channel_features([0.0]*127)
