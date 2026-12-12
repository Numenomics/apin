data {
  int<lower=1> d;
  vector[d] center;
  matrix[d, d] transform;
  real<lower=0, upper=1> weight;
  real<lower=0> distance;
  vector<lower=0>[2] nu;
}
parameters {
  vector[d] x;
}
model {
  vector[d] z = transform * (x - center);
  vector[2] lp;
  for (k in 1:2) {
    vector[d] delta = z;
    delta[1] += (1.5 - k) * distance;
    lp[k] = lgamma((nu[k] + d) / 2) - lgamma(nu[k] / 2)
            - 0.5 * d * log(nu[k])
            - 0.5 * (nu[k] + d) * log1p(dot_self(delta) / nu[k]);
  }
  target += log_mix(weight, lp[1], lp[2]);
}
