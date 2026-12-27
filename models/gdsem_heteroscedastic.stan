data {
  int<lower=1> N;
  int<lower=2> Px;
  int<lower=2> Py;
  matrix[N, Px] X;
  matrix[N, Py] Y;
}
parameters {
  vector[Px] nu_x;
  vector<lower=0>[Px] lambda_x;
  vector<lower=0>[Px] sigma_x;
  vector[Py - 1] nu_y_free;
  vector<lower=0>[Py - 1] lambda_y_free;
  vector<lower=0>[Py] sigma_y;
  real gamma0;
  real gamma1;
  real delta0;
  real delta1;
  vector[N] xi;
  vector[N] z_eta;
}
transformed parameters {
  // Marker-variable identification (Fazio & Bürkner, arXiv:2404.14124):
  // fix both intercept (nu_y[1] = 0) and loading (lambda_y[1] = 1) of the first Y indicator
  // so latent location gamma0 and latent scale delta0 are likelihood-identified.
  vector[Py] nu_y;
  nu_y[1] = 0.0;
  nu_y[2:Py] = nu_y_free;
  vector[Py] lambda_y;
  lambda_y[1] = 1.0;
  lambda_y[2:Py] = lambda_y_free;
  vector[N] mu_eta = gamma0 + gamma1 * xi;
  vector[N] sigma_eta = exp(delta0 + delta1 * xi);
  vector[N] eta = mu_eta + sigma_eta .* z_eta;
}
model {
  nu_x ~ normal(0, 2);
  lambda_x ~ lognormal(0, 0.5);
  sigma_x ~ exponential(1);
  nu_y_free ~ normal(0, 2);
  lambda_y_free ~ lognormal(0, 0.5);
  sigma_y ~ exponential(1);
  gamma0 ~ normal(0, 1.5);
  gamma1 ~ normal(0, 1.5);
  delta0 ~ normal(0, 1);
  delta1 ~ normal(0, 0.75);
  xi ~ std_normal();
  z_eta ~ std_normal();
  for (p in 1:Px) {
    X[, p] ~ normal(nu_x[p] + lambda_x[p] * xi, sigma_x[p]);
  }
  for (q in 1:Py) {
    Y[, q] ~ normal(nu_y[q] + lambda_y[q] * eta, sigma_y[q]);
  }
}
