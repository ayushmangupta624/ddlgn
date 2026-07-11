# Deep Differentiable Logic Gate Networks
 
This is a from-scratch, minimal PyTorch implementation of **Deep Differentiable Logic Gate Networks (DDLGNs)** from Petersen et al. (NeurIPS 2022) on binarized MNIST.
 
Paper: [Deep Differentiable Logic Gate Networks](https://arxiv.org/abs/2210.08277) 
 
I also wrote an accompanying [article](#) walking through the math and the implementation in detail:
  
## Results
 
Trained a straight (equal-width) DDLGN on binarized MNIST, using a configuration close to the paper's own setup:
 
<table style="width: 100%; border-collapse: collapse; margin: 1.5rem 0; font-size: 0.95rem;">
  <thead>
    <tr style="border-bottom: 2px solid #333;">
      <th style="text-align: left; padding: 0.6rem 0.75rem; font-weight: 600;">Hyperparameter</th>
      <th style="text-align: right; padding: 0.6rem 0.75rem; font-weight: 600;">Value</th>
    </tr>
  </thead>
  <tbody>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Layers</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">6</td>
    </tr>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Neurons per layer</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">8,000</td>
    </tr>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Batch size</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">100</td>
    </tr>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Learning rate</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">0.01</td>
    </tr>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Softmax temperature (τ)</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">10.0</td>
    </tr>
    <tr>
      <td style="padding: 0.6rem 0.75rem;">Epochs trained</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">10 (paper: 200)</td>
    </tr>
  </tbody>
</table>
<table style="width: 100%; border-collapse: collapse; margin: 1.5rem 0; font-size: 0.95rem;">
  <thead>
    <tr style="border-bottom: 2px solid #333;">
      <th style="text-align: left; padding: 0.6rem 0.75rem; font-weight: 600;">Metric</th>
      <th style="text-align: right; padding: 0.6rem 0.75rem; font-weight: 600;">Value</th>
    </tr>
  </thead>
  <tbody>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Soft (pre-discretization) test accuracy</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">96.79%</td>
    </tr>
    <tr style="border-bottom: 1px solid #ddd;">
      <td style="padding: 0.6rem 0.75rem;">Hard (post-discretization) test accuracy</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">96.26%</td>
    </tr>
    <tr>
      <td style="padding: 0.6rem 0.75rem;">Discretization gap</td>
      <td style="text-align: right; padding: 0.6rem 0.75rem;">0.53%</td>
    </tr>
  </tbody>
</table>
Training only for 10 (rather than the paper's 200) epochs leaves a somewhat larger discretization gap than the paper's reported figure (<0.1% at full convergence). This gap shrinks over the course of training as each neuron's softmax distribution becomes more sharply peaked around a single gate.
