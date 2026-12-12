data {
  int<lower=1, upper=2> groups;
  int<lower=10, upper=20> d;
  array[groups] int<lower=0, upper=1> noncentered;
  array[groups] int<lower=0, upper=1> historical;
  array[groups] vector[8] y;
  vector<lower=0>[8] sigma;
  matrix[d, d] rotation;
}
transformed data {
  if (d != 10 * groups) reject("invalid dimension");
}
parameters {
  vector[d] x;
}
model {
  vector[d] original = rotation * x;
  for (j in 1:groups) {
    int k = 10 * (j - 1);
    real mu = original[k + 1];
    real tau = exp(original[k + 2]);
    vector[8] theta = segment(original, k + 3, 8);
    if (historical[j] == 1) {
      mu ~ normal(0, 5);
      target += cauchy_lpdf(tau | 0, 5) + original[k + 2];
    } else {
      mu ~ normal(0, 10);
      target += normal_lpdf(tau | 0, 5) + original[k + 2];
    }
    if (noncentered[j] == 1) {
      theta ~ std_normal();
      theta = mu + tau * theta;
    } else {
      theta ~ normal(mu, tau);
    }
    y[j] ~ normal(theta, sigma);
  }
}
