# pandora

A semi-supervised, two-stage network intrusion detection system for NetFlow (nProbe) flows. 

A denoising autoencoder trained on benign traffic flags anomalous flows. The second stage uses the latent space and the residuals as input for a classifier trained on benign traffic and 
pseudo-anomalies. 

This NIDS assumes local sniffing and retraining. No model is shipped, just the optimal architecture and hyperparameters set. The complete retraining pipeline is one-class and assumes the anomaly-detection pattern.

This work is based on my master thesis and relied heavily on previous works, most notably EntropyStop (DOI: 10.1145/3637528) which gave the Denoising Autoencoder the much needed signal for early stop in the unsupervised environment.

Inference is pure NumPy and runs on CSV files or live
captures in just 50MB of memory.

It derives from my master's thesis work.

Branches: `main` holds the inference package, `training_pipeline` the training pipeline and the
test suite.
