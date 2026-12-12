data {
  int<lower=7, upper=7> d;
  int<lower=0, upper=1> counts;
  array[6] int<lower=0> y;
  matrix[d,d] rotation;
}
parameters {
  vector[d] x;
}
model {
  vector[d] original = rotation * x;
  real s = original[1];
  vector[6] theta = tail(original, 6);
  s ~ normal(-0.3, 0.65);
  theta ~ normal(0, exp(s));
  if (counts == 1) {
    y ~ poisson_log(theta + log(4.0));
  } else {
    y ~ binomial_logit(12, theta);
  }
}
