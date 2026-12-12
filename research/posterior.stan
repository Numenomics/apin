data {
  int<lower=2> d;
  int<lower=0,upper=5> kind;
  vector[d] center;
  matrix[d,d] transform;
  real<lower=0,upper=1> weight;
}
parameters { vector[d] x; }
model {
  vector[d] z = transform * (x - center);
  if (kind == 1) {
    target += -0.5 * (5 + d) * log1p(dot_self(z) / 5);
  } else if (kind == 2) {
    target += log_mix(weight, normal_lpdf(z[1] | -4, 1), normal_lpdf(z[1] | 4, 1));
    target += std_normal_lpdf(tail(z, d - 1));
  } else if (kind == 3) {
    target += normal_lpdf(z[1] | 0, 3);
    target += normal_lpdf(tail(z,d-1) | 0, exp(0.5 * z[1]));
  } else if (kind == 4) {
    z[2] -= 0.8 * (square(z[1]) - 1);
    target += std_normal_lpdf(z);
  } else if (kind == 5) {
    vector[8] y = [28, 8, -3, 7, -1, 1, 18, 12]';
    vector[8] sigma = [15, 10, 16, 11, 9, 11, 10, 18]';
    target += normal_lpdf(x[1] | 0, 10);
    target += normal_lpdf(tail(x, 8) | x[1], 5);
    target += normal_lpdf(y | tail(x, 8), sigma);
  } else {
    target += std_normal_lpdf(z);
  }
}
