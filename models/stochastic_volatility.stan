data {
  int<lower=2> T;
  vector[T] y;
}
parameters {
  real mu;
  real<lower=0, upper=1> phi_unit;
  real<lower=0> sigma;
  vector[T] h_std;
}
transformed parameters {
  real phi = 2 * phi_unit - 1;
  vector[T] h;
  h[1] = mu + h_std[1] * sigma / sqrt(4 * phi_unit * (1 - phi_unit));
  for (t in 2:T) {
    h[t] = mu + phi * (h[t - 1] - mu) + h_std[t] * sigma;
  }
}
model {
  mu ~ normal(0, 2);
  phi_unit ~ beta(18, 2);
  sigma ~ exponential(2);
  h_std ~ std_normal();
  y ~ normal(0, exp(0.5 * h));
}
