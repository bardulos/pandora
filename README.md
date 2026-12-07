# pandora

A semi-supervised, two-stage network intrusion detection system for NetFlow (nProbe) flows. 

A denoising autoencoder trained on benign traffic flags anomalous flows, and a classifier trained on
pseudo-anomalies refines the decision. The complete pipeline is one-class and assumes the anomaly-detection pattern.

Inference is pure NumPy and runs on CSV files or live
captures in just 50MB of memory.

It derives from my master's thesis work.

Branches: `main` holds the inference package, `training_pipeline` the training pipeline and the
test suite.
