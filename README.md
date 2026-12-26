We trained two dense neural networks on MNIST for 15 epochs each, using seed 42 and the same split of 55,000 training images and 5,000 validation images. The 128-neuron model improved peak validation accuracy by 0.40 percentage points over the 64-neuron model. It first reached its best validation accuracy at epoch 12, so we evaluated that checkpoint on the separate set of 10,000 test images and got 97.83% accuracy.

| Hidden neurons | First best epoch | Best validation accuracy | Test accuracy |
| ---: | ---: | ---: | ---: |
| 64 | 12 | 97.60% (4,880/5,000) | Not evaluated |
| 128 | 12 | 98.00% (4,900/5,000) | 97.83% (9,783/10,000) |
