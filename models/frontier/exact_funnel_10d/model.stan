// Neal's funnel on u = A * z + b: u[1] ~ N(0, v_sd), u[2:D] | u[1] ~ N(0, exp(u[1] / 2)).
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  real<lower=0> v_sd;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += normal_lpdf(u[1] | 0, v_sd) + normal_lpdf(u[2:D] | 0, exp(0.5 * u[1])) + log_abs_det_A;
}
