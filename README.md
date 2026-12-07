# pandora

A semi-supervised, two-stage network intrusion detection system for NetFlow (nProbe) flows. A
denoising autoencoder trained on benign traffic flags anomalous flows, and a classifier trained on
pseudo-anomalies refines the decision. Inference is pure NumPy and runs on CSV files or live
captures.

It derives from my master's thesis work.

Branches: `main` holds the inference package, `training_pipeline` the training pipeline and the
test suite.
