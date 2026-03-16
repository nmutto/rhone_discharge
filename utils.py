"""
Utility functions and classes for MLP training, data preprocessing,
evaluation, and visualization for time series regression.
"""
import os
from typing import Callable
from datetime import datetime, timezone, timedelta

import numpy as np
import h5py
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import torch as T
from tqdm import tqdm
from pypdf import PdfWriter

# ---------------------------------------------------------------------
# Early stopping utility
# ---------------------------------------------------------------------
class EarlyStopper():
    """
    Implements early stopping during training to prevent overfitting.

    Parameters
    ----------
    patience : int
        Number of epochs to wait after last improvement before stopping.
    min_delta : float
        Minimum improvement in validation loss to reset the patience counter.
    """

    def __init__(self, patience: int=1, min_delta: float=0.):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float("inf")

    def early_stop(self, validation_loss: float):
        """
        Determines whether training should stop early based on validation loss.

        Returns
        -------
        bool
            True if training should stop, False otherwise.
        """
        if (validation_loss + self.min_delta) < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


# ---------------------------------------------------------------------
# Model checkpointing utility
# ---------------------------------------------------------------------
class ModelCheckpoint():
    """
    Keeps track of the best model based on validation loss and saves it to disk.

    Parameters
    ----------
    model_path : str
        Path to save the best model weights.
    """

    def __init__(self, model_path: str="best_model.pth"):
        self.best_model = None
        self.best_loss = float("inf")
        self.model_path = model_path

    def check(self, model: T.nn.Module, loss: float):
        """
        Updates the best model if the current loss is lower than previous best.

        Parameters
        ----------
        model : T.nn.Module
            Current PyTorch model.
        loss : float
            Current validation loss.
        """
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_model = model
            T.save(model.state_dict(), self.model_path)


# ---------------------------------------------------------------------
# Load hyperparameters from configuration dictionary
# ---------------------------------------------------------------------
def load_hyperparameters(config: dict) -> dict:
    """
    Parses configuration and returns a dictionary of hyperparameters with
    instantiated PyTorch objects for activation and loss.

    Parameters
    ----------
    config : dict
        Configuration dictionary from TOML file.

    Returns
    -------
    dict
        Dictionary with hyperparameters ready for model building and training.
    """

    activation_function_dict = {
        "LeakyReLU": T.nn.LeakyReLU(),
        "ReLU": T.nn.ReLU(),
        "Hardtanh": T.nn.Hardtanh(),
        "Tanh": T.nn.Tanh(),
        "Sigmoid": T.nn.Sigmoid(),
    }

    loss_function_dict = {
        "MSELoss": T.nn.MSELoss(),
        "L1Loss": T.nn.L1Loss(),
        "SmoothL1Loss": T.nn.SmoothL1Loss(),
        "HuberLoss": T.nn.HuberLoss(),
    }

    hp = {}
    # Consider keys under "model" and "training" sections
    hyperparameter_keys = [k for k in config.keys() if k in ["model", "training"]]
    for key in hyperparameter_keys:
        for k,v in config[key].items():
            if k == "activation":
                hp[k] = activation_function_dict[v]
            elif k == "loss":
                hp[k] = loss_function_dict[v]
            else:
                hp[k] = v

    return hp


# ---------------------------------------------------------------------
# Build a fully connected neural network (MLP)
# ---------------------------------------------------------------------
def build_model(
    n_features: int,
    dim_hidden: int,
    n_layers: int,
    dim_out: int = 1,
    activation: T.nn.Module = T.nn.ReLU(),
) -> T.nn.Module:
    """
    Build a multi-layer perceptron (MLP) with given configuration.

    Parameters
    ----------
    n_features : int
        Input feature dimension.
    dim_hidden : int
        Hidden layer size.
    n_layers : int
        Number of hidden layers.
    dim_out : int
        Output dimension.
    activation : T.nn.Module
        Activation function to use after each hidden layer.

    Returns
    -------
    T.nn.Module
        PyTorch sequential model.
    """

    layers = []

    # Input -> first hidden
    layers.append(T.nn.Linear(n_features, dim_hidden))
    layers.append(activation)

    # Hidden -> hidden (repeated)
    for _ in range(n_layers - 1):
        layers.append(T.nn.Linear(dim_hidden, dim_hidden))
        layers.append(activation)

    # Final output layer
    layers.append(T.nn.Linear(dim_hidden, dim_out))

    return T.nn.Sequential(*layers)


# ---------------------------------------------------------------------
# Convert numpy arrays to PyTorch DataLoader
# ---------------------------------------------------------------------
def get_dataloader(input_features: np.ndarray, target: np.ndarray, batch_size: int) -> T.utils.data.DataLoader:
    """
    Create a PyTorch DataLoader from feature and target arrays.

    Parameters
    ----------
    input_features : np.ndarray
        Feature matrix (N x n_features).
    target : np.ndarray
        Target matrix (N x n_targets).
    batch_size : int
        Batch size.

    Returns
    -------
    T.utils.data.DataLoader
        DataLoader for batching and shuffling.
    """
    features_torch = T.tensor(input_features).float() # Create a tensor from the input features
    targets_torch = T.tensor(target).float() # Create a tensor from the labels

    # To use a dataloader our data needs to be a pytorch dataset, from which the dataloader nows
    # how to load data; here we will simply use a tensor dataset, which takes a number of tensors
    # which are loaded together
    dataset = T.utils.data.TensorDataset(features_torch, targets_torch) # Create a tensor dataset from the features and labels

    # we want to shuffle the order of our training dataset before we batch it
    # to obtain consistent noise from the batching throughout our training
    # Create a dataloader from the dataset with the given batch size and shuffle=True
    torch_dataloader = T.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return torch_dataloader

# ---------------------------------------------------------------------
# Helper to generate future target sequences for regression
# ---------------------------------------------------------------------
def future_targets(times: np.ndarray, values: np.ndarray, time_delta: timedelta):
    """
    Generates sequences of future values for each time point.

    Parameters
    ----------
    times : np.ndarray
        Array of datetime objects.
    values : np.ndarray
        Corresponding observed values.
    time_delta : timedelta
        Prediction horizon for future targets.

    Returns
    -------
    list of np.ndarray
        Future target sequences for each time index.
    """
    results = []
    end = 0

    for i,t in enumerate(times):
        upper = t + time_delta
        while end < len(times) and times[end] <= upper:
            end += 1
        results.append(values[i:end])

    return results


# ---------------------------------------------------------------------
# Pad sequences of variable length
# ---------------------------------------------------------------------
def pad_sequences(seqs, pad_value=np.nan):
    """
    Pad a list of sequences to the same length.

    Parameters
    ----------
    seqs : list of array-like
        Sequences of variable length.
    pad_value : float
        Value used for padding.

    Returns
    -------
    np.ndarray
        Padded array of shape (n_sequences, max_length).
    """
    L = max(len(s) for s in seqs)
    out = np.full((len(seqs), L), pad_value, dtype=np.float32)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s

    return out


# ---------------------------------------------------------------------
# Preprocess dataset: normalize and split into train/valid/test
# ---------------------------------------------------------------------
def preprocess_data(data_path, feature_list, n_hours_prediction, data_fraction_to_use, train_split, valid_split):
    """
    Reads raw HDF5 data, extracts features and targets, applies standard scaling,
    and splits into training, validation, and optionally test sets.

    Returns
    -------
    scaled_data : dict
        Dictionary with keys "training", "validation", and optionally "test".
    preprocessors : dict
        StandardScaler objects for features and target.
    """
    station_feature_names = {
        "2009": "Rhone - Porte du Scex",
        "2170": "Arve - Geneve, Bout du Monde",
        "2174": "Rhone - Chancy, Aux Ripes",
        "2606": "Rhone - Geneve, Halle de l'Ile",
        "2027": "Lac Leman - St-Prex",
        "GVE": "Geneve / Cointrin",
    }

    data = read_data(data_path)

    # Compute future targets for regression
    prediction_timespan = timedelta(hours=n_hours_prediction)

    targets = future_targets(data["datetime"], data["2606"], prediction_timespan)
    targets = pad_sequences(targets, pad_value=np.nan)

    dataset = {
        "features": np.column_stack([data[f] for f in feature_list]),
        "targets": targets,
    }

    # Sample a fraction of data for training/testing
    idx = np.random.permutation(int(data_fraction_to_use*len(dataset["features"])))
    features = dataset["features"][idx]
    target = dataset["targets"][idx]

    # Split data into training/validation/test sets
    n_data = target.shape[0]
    n_train = int(train_split*n_data)
    n_valid = int(valid_split*n_data)

    training_features = features[:n_train]
    validation_features = features[n_train:n_train+n_valid]
    test_features = features[n_train+n_valid:]

    training_target = target[:n_train]
    validation_target = target[n_train:n_train+n_valid]
    test_target = target[n_train+n_valid:]

    # Scale features and targets
    preprocessor_features = StandardScaler()
    preprocessor_target = StandardScaler()

    training_features = preprocessor_features.fit_transform(training_features)
    validation_features = preprocessor_features.transform(validation_features)
    test_features = preprocessor_features.transform(test_features)

    training_target = preprocessor_target.fit_transform(training_target)
    validation_target = preprocessor_target.transform(validation_target)
    test_target = preprocessor_target.transform(test_target)

    scaled_data = {
        "training": {"features": training_features, "target": training_target},
        "validation": {"features": validation_features, "target": validation_target},
        "test": {"features": test_features, "target": test_target},
    }

    preprocessors = {"features": preprocessor_features, "target": preprocessor_target}

    return scaled_data, preprocessors


# ---------------------------------------------------------------------
# Read raw data from HDF5 file and generate datetime features
# ---------------------------------------------------------------------
def read_data(path):
    """
    Read data from HDF5 file and generate derived datetime features.

    Returns
    -------
    data : dict
        Dictionary with keys "datetime", "Hour", "Day", "Month", and station IDs.
    """
    data = {}
    with h5py.File(path, "r") as f:
        for key in f.keys():
            if key == "unix_time":
                unix_time = np.array(f[key])
            else:
                data[key] = np.array(f[key])

    # Convert UNIX timestamps to local datetime
    date = np.array([datetime.fromtimestamp(t, tz=timezone.utc).astimezone() for t in unix_time])

    data.update({
        "datetime": date,
        "Hour": np.array([t.hour for t in date]),
        "Day": np.array([t.isoweekday() for t in date]),
        "Month": np.array([t.month for t in date]),
    })

    return data


# ---------------------------------------------------------------------
# Single epoch training loop
# ---------------------------------------------------------------------
def training_loop(model, loss_fun, optimizer, train_loader, device):
    """
    Run one training epoch.

    Returns
    -------
    float
        Mean training loss over batches.
    """
    # put the model in training mode
    model.train()
    epoch_loss_training = 0

    for x_batch, y_batch in train_loader:
        y_batch = T.nan_to_num(y_batch) # Handle NaNs
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        loss = loss_fun(model(x_batch), y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss_training += loss.item()

    latest_loss_training = epoch_loss_training/len(train_loader)

    return latest_loss_training


# ---------------------------------------------------------------------
# Single epoch validation loop
# ---------------------------------------------------------------------
def validation_loop(model, loss_fun, valid_loader, device):
    """
    Run one validation epoch.

    Returns
    -------
    float
        Mean validation loss over batches.
    """
    # put the model in evaluation mode
    model.eval()
    epoch_loss_validation = 0

    with T.no_grad():
        for x_valid, y_valid in valid_loader:
            y_valid = T.nan_to_num(y_valid) # Handle NaNs
            x_valid = x_valid.to(device)
            y_valid = y_valid.to(device)
            loss = loss_fun(model(x_valid), y_valid)
            epoch_loss_validation += loss.item()

        latest_loss_validation = epoch_loss_validation/len(valid_loader)

    return latest_loss_validation


# ---------------------------------------------------------------------
# Full training routine with early stopping and checkpointing
# ---------------------------------------------------------------------
def fit(
    model: T.nn.Module,
    optimizer: T.optim.Optimizer,
    loss_fun: Callable[[T.Tensor, T.Tensor], T.Tensor],
    train_loader: T.utils.data.DataLoader,
    valid_loader: T.utils.data.DataLoader,
    n_epochs: int,
    patience: int,
    min_delta: float,
    model_path: str,
    device: T.device,
):
    """
    Train the model with early stopping and checkpointing.

    Returns
    -------
    tuple
        Arrays of training and validation losses per epoch.
    """
    # Create instance of EarlyStopper
    early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)
    # Create instance of ModelCheckpoint
    checkpoint = ModelCheckpoint(model_path)

    losses_train = []
    losses_valid = []

    pbar = tqdm(range(n_epochs), desc="Training", ascii=True, unit="Epoch", unit_scale=True)
    for epoch in range(n_epochs):

        # training
        losses_train.append(training_loop(
            model=model,
            loss_fun=loss_fun,
            optimizer=optimizer,
            train_loader=train_loader,
            device=device,
        ))

        # validation
        losses_valid.append(validation_loop(
            model=model,
            loss_fun=loss_fun,
            valid_loader=valid_loader,
            device=device,
        ))

        # Log losses to the progress bar
        pbar.set_postfix(train_loss=f"{losses_train[-1]:.4f}", valid_loss=f"{losses_valid[-1]:.4f}")

        # Check the model
        checkpoint.check(model, losses_valid[-1])

        # Run the early stopper to check if we should stop training beforehand
        if early_stopper.early_stop(losses_valid[-1]):
            print(f"Early stopping at epoch {epoch}.")
            break

        pbar.update(1)

    return np.array(losses_train), np.array(losses_valid)


# ---------------------------------------------------------------------
# Visualize model predictions vs targets
# ---------------------------------------------------------------------
def visualize_output(output_path, target, prediction, sigma, n):
    """
    Generate plots comparing predicted vs target time series with uncertainty bands.

    Saves a single combined PDF with all plots.

    Parameters
    ----------
    output_path : str
        Directory to save plots.
    target : np.ndarray
        True target sequences.
    prediction : np.ndarray
        Predicted sequences.
    sigma : float or np.ndarray
        Root mean squared deviation of predictions (uncertainty).
    n : int
        Number of sequences to randomly visualize.
    """
    idxs = np.random.choice(range(target.shape[0]), size=n, replace=False)
    timespan = target.shape[-1]//3.
    time = np.linspace(0., timespan, target.shape[-1])

    for j,i in enumerate(idxs):

        fig, axes = plt.subplots(2, 1, figsize=(10,8), sharex=True, gridspec_kw={"wspace": 0., "hspace": 0.})
        # fig.suptitle(f"ID number {j}")

        relative_error = (target[i] - prediction[i])/target[i]

        # Plot target vs prediction with uncertainty bands
        axes[0].plot(time, target[i], color="royalblue", label="Target")
        axes[0].plot(time, prediction[i], color="firebrick", label="Prediction")
        axes[0].fill_between(time, prediction[i]-sigma, prediction[i]+sigma, color="coral", alpha=0.3, label=r"$1\sigma$")
        axes[0].fill_between(time, prediction[i]-2.*sigma, prediction[i]+2.*sigma, color="coral", alpha=0.1, label=r"$2\sigma$")
        axes[0].set_ylabel(r"Flow [m$^3$ s$^{-1}$]")
        axes[0].grid(lw=0.2)
        axes[0].legend()

        # Plot relative error
        axes[1].plot(time, relative_error, color="black", lw=2.)
        axes[1].set_ylim([-1.,1.])
        axes[1].axhline(np.mean(np.nan_to_num(relative_error, nan=np.mean(relative_error[~np.isnan(relative_error)]))),
                        linestyle="--", lw=2., color="green", label="Mean relative difference")
        axes[1].set_ylabel(r"Relative difference")
        axes[1].set_xlabel(r"Time [h]")
        axes[1].grid(lw=0.2)
        axes[1].legend()

        fig.savefig(os.path.join(output_path, f"Target_vs_prediction_{j}.pdf"), bbox_inches="tight")
        plt.close()

    # Combine PDFs into one file and remove individual PDFs
    pdfs = [os.path.join(output_path, f"Target_vs_prediction_{j}.pdf") for j in range(n)]
    writer = PdfWriter()
    for pdf in pdfs:
        writer.append(pdf)
        os.remove(pdf)
    with open(os.path.join(output_path, "Target_vs_prediction.pdf"), "wb") as f:
        writer.write(f)


# ---------------------------------------------------------------------
# Generate predictions for a model with optional inverse scaling
# ---------------------------------------------------------------------
def predict(model: T.nn.Module, input: np.ndarray, device: T.device, preprocessor=None):
    """
    Predict outputs for given input features.

    Parameters
    ----------
    model : T.nn.Module
        Trained PyTorch model.
    input : np.ndarray
        Input features.
    device : T.device
        Device to run the model on.
    preprocessor : StandardScaler, optional
        If provided, inverse transform the predictions.

    Returns
    -------
    np.ndarray
        Model predictions, optionally unscaled.
    """
    output = model(T.tensor(input).float().to(device)).detach().cpu().numpy()
    if preprocessor is not None:
        output = preprocessor.inverse_transform(output)

    return output


# ---------------------------------------------------------------------
# Get the device information
# ---------------------------------------------------------------------
def get_device(use_gpu: bool = True) -> T.device:
    """
    Determine and return the appropriate PyTorch device.

    Parameters
    ----------
    use_gpu : bool, optional
        Whether to attempt to use a GPU backend. If False, the CPU device
        is returned unconditionally. Default is True.

    Returns
    -------
    torch.device
        A PyTorch device object corresponding to one of:
        - "cuda" if a CUDA-capable GPU is available
        - "mps" if running on Apple hardware with MPS support
        - "cpu" if GPU usage is disabled or no supported GPU backend exists
    """
    if not use_gpu:
        return T.device("cpu")

    if T.cuda.is_available():
        return T.device("cuda")
    elif T.backends.mps.is_available():
        return T.device("mps")
    else:
        print(
            "*** Warning ***\n"
            "No supported GPU backend (CUDA or Apple MPS) is available. "
            "Falling back to CPU.\n"
        )
        return T.device("cpu")
