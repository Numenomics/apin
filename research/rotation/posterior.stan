data {
  int<lower=10, upper=10> d;
  int<lower=0, upper=1> noncentered;
  matrix[d, d] rotation;
  vector[8] y;
  vector<lower=0>[8] sigma;
}
parameters {
  vector[d] x;
}
model {
  vector[d] original = rotation * x;
  real mu = original[1];
  real tau = exp(original[2]);
  vector[8] theta = tail(original, 8);
  mu ~ normal(0, 10);
  target += normal_lpdf(tau | 0, 5) + original[2];
  if (noncentered == 1) {
    theta ~ std_normal();
    theta = mu + tau * theta;
  } else {
    theta ~ normal(mu, tau);
  }
  y ~ normal(theta, sigma);
}
