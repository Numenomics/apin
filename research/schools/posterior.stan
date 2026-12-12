data {
  int<lower=10, upper=10> d;
  int<lower=0, upper=1> noncentered;
  vector[8] y;
  vector<lower=0>[8] sigma;
}
parameters {
  vector[d] x;
}
model {
  real mu = x[1];
  real tau = exp(x[2]);
  vector[8] theta = tail(x, 8);
  mu ~ normal(0, 10);
  target += normal_lpdf(tau | 0, 5) + x[2];
  if (noncentered == 1) {
    theta ~ std_normal();
    theta = mu + tau * theta;
  } else {
    theta ~ normal(mu, tau);
  }
  y ~ normal(theta, sigma);
}
