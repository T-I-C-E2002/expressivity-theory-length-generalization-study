# Fourier analysis of modular addition: an engineer's derivation

## 1. Why Fourier rather than a random probe?

The input vocabulary is the finite cyclic group `Z_p`. Its one-dimensional complex irreducible representations are characters

    chi_k(a) = exp(2*pi*i*k*a/p),  k=0,...,p-1.

These are ideal coordinates for modular addition because

    chi_k((a+b) mod p) = chi_k(a)*chi_k(b).

A network can embed two numbers as points on a circle and combine the angles, instead of memorizing a `p × p` table. This is the 'clock algorithm'.

## 2. Derive the local computation from trigonometry

Define theta_a = 2*pi*k*a/p and similarly for b. Encode each element as the two-vector

    v_k(a) = (cos theta_a, sin theta_a).

Then the desired combined representation has coordinates

    cos(theta_a+theta_b) = cos(theta_a)cos(theta_b)-sin(theta_a)sin(theta_b)
    sin(theta_a+theta_b) = sin(theta_a)cos(theta_b)+cos(theta_a)sin(theta_b).

The output for class c can be scored by the dot product

    v_k(a+b) dot v_k(c) = cos(2*pi*k*(a+b-c)/p).

Several frequencies can contribute additively. In our analytic example they are `{4,10,26}`. For a trained model these depend on architecture, seed, modulus, and training.

## 3. How to calculate the 1D FFT of embeddings

Suppose a trained model has embeddings `E` with shape `[p, d_model]`, one row per input integer. For each column d:

    Ehat[k,d] = sum_{a=0}^{p-1} E[a,d] * exp(-2*pi*i*k*a/p).

This is `np.fft.fft(E,axis=0)`, up to scaling. Aggregate dimensions:

    S_E(k) = sum_d |Ehat[k,d]|^2.

Why pairs? If E contains a real cosine of frequency k, the spectrum has symmetric peaks at k and (p-k). A sine has the same pair with different complex phases. For p=113, k=4 corresponds to k=109 on the opposite side.

Interpretation: a peak tells you the embedding varies periodically with vocabulary index. It does not by itself show that a downstream MLP actually uses the mode.

## 4. How to calculate the FFT of complete logits

Evaluate the trained model for **all** p^2 input pairs `(a,b)` and record every output class logit c:

    L[a,b,c] shape = [p,p,p]

This is different from measuring only accuracy or the correct-class logit. An analytic clock contribution is

    L_k[a,b,c] = cos(2*pi*k*(a+b-c)/p).

Using Euler's identity, this equals

    1/2 exp(2*pi*i*k*a/p) exp(2*pi*i*k*b/p) exp(-2*pi*i*k*c/p)
      + complex conjugate.

Therefore its 3D discrete Fourier transform is supported at

    (k,k,-k mod p) and (-k,-k,k mod p).

If we sum squared 3D FFT coefficients over the output-frequency axis, the operand-frequency heatmap peaks at `(k,k)`, **on the diagonal**, not uniformly everywhere.

What if the model uses a correct output score distribution but implements modular addition through another circuit? The logits may still have strong clock-like Fourier features. Function-level Fourier structure does not uniquely determine the neural mechanism. This is why activation-level interventions and circuit analysis matter.

## 5. Use spectra to formulate causal hypotheses

A good first analysis for a trained model:

1. Export E and L from the *same checkpoint* and confirm held-out accuracy.
2. Plot the embedding FFT and output-logit 3D diagonal FFT peaks.
3. Compare whether frequencies like 4, 10, and 26 occur in both.
4. Inspect MLP/attention activations as functions of input numbers.
5. Change only the projected sine/cosine subspace at a particular hook point, then rerun the model. Does removing the k=10 component specifically damage output behavior attributable to it?
6. Compare with random frequency removals and a no-intervention control.

A probe/readout finding frequencies is not equivalent to showing causal use. It is especially important to keep frequency **magnitudes, phases, and pairings** rather than only reporting peak indices.

## 6. A research extension

Once you can read out which Fourier components encode the modular sum, you may hypothesize a *local composition primitive* implementing angle addition. The causal test is not just that an activation encodes `a+b`, but that replacing the encoded operand (or filtered Fourier component) produces exactly the counterfactual prediction of that primitive.

This is the bridge from calibration to our Q2→Q3 **predictive mechanistic intervention** research.
