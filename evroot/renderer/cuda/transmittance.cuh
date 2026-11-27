#pragma once
// C1 remapping of prefix transmittance. Contributions telescope as
// F(T_before)-F(T_after); the Gaussian crossing the cutoff is NEVER skipped.
// F=0 below epsilon and F=T above 2*epsilon. For bounded colors the error
// against the untruncated composite is at most 2*epsilon per channel for
// colors/background in [0,1], or 2*epsilon times their range otherwise.
template<typename S> __device__ inline S tail_transmittance(S t, S epsilon) {
  if(t<=epsilon)return S(0);
  if(t>=S(2)*epsilon)return t;
  S q=(t-epsilon)/epsilon;
  return t*q*q*(S(3)-S(2)*q);
}
template<typename S> __device__ inline S tail_derivative(S t, S epsilon) {
  if(t<=epsilon)return S(0);
  if(t>=S(2)*epsilon)return S(1);
  S q=(t-epsilon)/epsilon;
  return q*q*(S(3)-S(2)*q)+t*S(6)*q*(S(1)-q)/epsilon;
}
