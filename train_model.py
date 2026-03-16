"""
Main training, evaluation, and visualization script for an MLP-based regression model.

The script performs the following steps:
1. Load configuration and set random seeds
2. Prepare output directories and persist configuration
3. Load and preprocess data
4. Build model, optimizer, and loss
5. Train the model (or load a pretrained one)
6. Evaluate performance on test or validation data
7. Save diagnostics and generate plots
"""

import os
import sys

import numpy as np
import toml
import torch as T
import matplotlib.pyplot as plt
import joblib

import utils as u

# ---------------------------------------------------------------------
# Global plotting configuration (LaTeX-style)
# ---------------------------------------------------------------------
plt.rcParams.update({
    "axes.axisbelow": True,
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 15,
})

def main(config_path: str) -> None:
    """
    Entry point for training and evaluating the MLP model.

    Parameters
    ----------
    config_path : str
        Path to the TOML configuration file controlling the run.
    """


    # -----------------------------------------------------------------
    # Load configuration and initialize random seeds for reproducibility
    # -----------------------------------------------------------------
    config = toml.load(config_path)


    # ---------------------------------------------------------
    # Select compute device
    # ---------------------------------------------------------
    device = u.get_device(config["run"]["gpu"])

    np.random.seed(config["run"]["seed"])
    T.manual_seed(config["run"]["seed"])

    # Seed Apple MPS backend if available and enabled
    # Backend-specific seeding
    if device.type == "cuda":
        T.cuda.manual_seed_all(config["run"]["seed"])
    elif device.type == "mps":
        T.mps.manual_seed(config["run"]["seed"])


    # ---------------------------------------------------------
    # Create (or overwrite) output directory for this run
    # ---------------------------------------------------------
    output_folder_path = config["input_output"]["output_folder"]

    if os.path.exists(output_folder_path):
        if not config["input_output"]["overwrite"]:
            print("Output folder exists already. Exiting.")
            sys.exit()
        else:
            print(f"Overwriting results at {output_folder_path}")
    else:
        os.makedirs(output_folder_path, exist_ok=True)
        print(f"Directory created at: {output_folder_path}")

    # Save a copy of the configuration used for this run
    with open(os.path.join(output_folder_path, "config.toml"), "w") as f:
        toml.dump(config, f)


    # ---------------------------------------------------------
    # Load hyperparameters (e.g. from config or tuning results)
    # ---------------------------------------------------------
    hyperpars = u.load_hyperparameters(config)


    # ---------------------------------------------------------
    # Assemble feature list and determine input dimensionality
    # ---------------------------------------------------------
    features = (
        config["run"]["station_features"]
        + config["run"]["time_features"]
    )
    n_features = len(features)


    # ---------------------------------------------------------
    # Load, preprocess, and split the data
    #
    # scaled_data contains normalized features/targets for
    # training, validation, and optionally test sets.
    #
    # preprocessors contains the fitted scalers needed to
    # invert transformations later.
    # ---------------------------------------------------------
    scaled_data, preprocessors = u.preprocess_data(
        data_path=config["input_output"]["input_data"],
        feature_list=features,
        n_hours_prediction=config["run"]["n_hours_prediction"],
        data_fraction_to_use=config["run"]["data_fraction"],
        train_split=config["run"]["train_split"],
        valid_split=config["run"]["valid_split"],
    )

    if not config["run"]["read_model"]:

        joblib.dump(preprocessors["features"], os.path.join(output_folder_path, "feature_scaler.joblib"))
        joblib.dump(preprocessors["target"], os.path.join(output_folder_path, "target_scaler.joblib"))

    # Output dimensionality inferred from target shape
    n_dim_out = scaled_data["training"]["target"].shape[-1]


    # ---------------------------------------------------------
    # Construct PyTorch DataLoaders for training and validation
    # ---------------------------------------------------------
    data_loader = {
        ds: u.get_dataloader(
            input_features=scaled_data[ds]["features"],
            target=scaled_data[ds]["target"],
            batch_size=hyperpars['batch_size']
        )
        for ds in ["training", "validation"]
    }


    # ---------------------------------------------------------
    # Log hyperparameters for transparency and reproducibility
    # ---------------------------------------------------------
    print("Running MLP with hyperparameters:")
    for hp,v in hyperpars.items():
        print(f"{hp}: {v}")
    print("Using device:", device)


    # ---------------------------------------------------------
    # Build the neural network model
    # ---------------------------------------------------------
    model = u.build_model(
        n_features=n_features,
        dim_hidden=hyperpars['dim_hidden'],
        dim_out=n_dim_out,
        n_layers=hyperpars["n_layers"],
        activation=hyperpars["activation"],
    ).to(device)


    # ---------------------------------------------------------
    # Optimizer and loss function
    # ---------------------------------------------------------
    optimizer = T.optim.Adam(
        model.parameters(),
        lr=hyperpars["learning_rate"],
        weight_decay=hyperpars["weight_decay"]
    )

    loss_fun = hyperpars["loss"].to(device)

    # Path where the best model weights will be saved
    output_modelname = f"{config['input_output']['model_name']}.pth"
    model_path = os.path.join(output_folder_path, output_modelname)


    # ---------------------------------------------------------
    # Train the model unless an existing model should be reused
    # ---------------------------------------------------------
    if not config["run"]["read_model"]:

        losses_train, losses_valid = u.fit(
            model=model,
            optimizer=optimizer,
            loss_fun=loss_fun,
            train_loader=data_loader["training"],
            valid_loader=data_loader["validation"],
            n_epochs=hyperpars["epochs"],
            patience=hyperpars["patience"],
            min_delta=hyperpars["min_delta"],
            model_path=model_path,
            device=device
        )

        # Save losses
        np.savetxt(
            os.path.join(output_folder_path, "loss_values.txt"),
            np.column_stack((losses_train, losses_valid))
        )


    # ---------------------------------------------------------
    # Load best model
    # ---------------------------------------------------------
    model.load_state_dict(T.load(model_path, map_location=device))
    losses_train, losses_valid = np.loadtxt(
        os.path.join(output_folder_path, "loss_values.txt"),
        unpack=True
    )


    # ---------------------------------------------------------
    # Generate predictions and invert preprocessing
    #
    # Prefer test set if available, otherwise fall back to
    # validation set.
    # ---------------------------------------------------------
    test_features = preprocessors["features"].inverse_transform(
        scaled_data["test"]["features"]
    )
    test_prediction = u.predict(
        model,
        scaled_data["test"]["features"],
        device,
        preprocessors["target"]
    )
    test_target = preprocessors["target"].inverse_transform(
        scaled_data["test"]["target"]
    )

    validation_features = preprocessors["features"].inverse_transform(
        scaled_data["validation"]["features"]
    )
    validation_prediction = u.predict(
        model,
        scaled_data["validation"]["features"],
        device,
        preprocessors["target"]
    )
    validation_target = preprocessors["target"].inverse_transform(
        scaled_data["validation"]["target"]
    )

    # ---------------------------------------------------------
    # Error analysis
    # ---------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        relative_error_with_nan = (validation_target - validation_prediction) / validation_target

    # Per-output standard deviation of absolute error
    target_minus_prediction_sq = (validation_target - validation_prediction)**2.
    sigma_per_point = np.sqrt(
        np.nan_to_num(
            target_minus_prediction_sq,
            nan=np.mean(target_minus_prediction_sq[~np.isnan(target_minus_prediction_sq)])
        ).sum(axis=0)/target_minus_prediction_sq.shape[0]
    )

    # Replace NaNs in relative error by global mean
    mean_relative_error_without_nan = np.mean(
        relative_error_with_nan[~np.isnan(relative_error_with_nan)]
    )
    relative_error = np.nan_to_num(
        relative_error_with_nan,
        nan=mean_relative_error_without_nan
    )

    # Average relative error over prediction horizon
    mean_relative_error_over_time = np.mean(relative_error, axis=-1)

    # ---------------------------------------------------------
    # Create plots summarizing training and prediction quality
    # ---------------------------------------------------------
    output_folder_path_plots = os.path.join(output_folder_path, "plots")
    os.makedirs(output_folder_path_plots, exist_ok=True)

    fig, axes = plt.subplots(1,3, figsize=(15,4))

    # Training and validation loss curves
    axes[0].plot(losses_train, color="royalblue", lw=1., label="Training loss")
    axes[0].plot(losses_valid, color="firebrick", lw=1., label="Validation loss")
    axes[0].axvline(
        np.argmin(losses_valid),
        color="black",
        lw=1.,
        linestyle="--",
        label="Best Model Epoch"
    )
    axes[0].set_xlabel(r"Epoch")
    axes[0].set_ylabel(r"Loss")
    axes[0].legend()

    # Validation-to-training loss ratio
    axes[1].plot(losses_valid/losses_train, color="black", lw=1.)
    axes[1].set_xlabel(r"Epoch")
    axes[1].set_ylabel(r"Validation loss / Training loss")

    # Distribution of mean relative error
    axes[2].hist(
        mean_relative_error_over_time,
        50,
        range=[-1,1],
        histtype="step",
        color="black"
    )
    axes[2].set_xlabel(
        f"Mean relative error per {config['run']['n_hours_prediction']}h prediction"
    )
    axes[2].set_ylabel(r"Number of predictions")

    fig.savefig(
        os.path.join(output_folder_path_plots, "Performance.pdf"),
        bbox_inches="tight"
    )
    plt.close()

    # ---------------------------------------------------------
    # Save diagnostics and generate plots
    # ---------------------------------------------------------
    np.savetxt(os.path.join(output_folder_path, "std.txt"), sigma_per_point)
    np.savetxt(
        os.path.join(output_folder_path, "mean_relative_difference_over_time.txt"),
        mean_relative_error_over_time
    )

    u.visualize_output(
        output_folder_path_plots,
        test_target,
        test_prediction,
        sigma_per_point,
        config["input_output"]["n_check_plots"]
    )


if __name__ == "__main__":

    main(sys.argv[-1])
