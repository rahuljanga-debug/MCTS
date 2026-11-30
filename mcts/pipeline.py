import hashlib
import itertools
import json


# ==================================================
# 1. FIXED CONFIGURATION
# ==================================================

RANDOM_STATE = 42

SVM_C = 1.0
SVM_MAX_ITER = 5000


# ==================================================
# 2. MCTS SEARCH SPACE
# ==================================================

SEARCH_SPACE = {

    # ------------------------------
    # TEXT PARAMETERS
    # ------------------------------

    "lowercase": [
        True,
        False
    ],

    "stop_words": [
        "english",
        None
    ],

    "ngram_range": [
        (1, 1),
        (1, 2)
    ],

    "max_text_features": [
        5000,
        10000
    ],


    # ------------------------------
    # IMAGE PARAMETERS
    # ------------------------------

    "image_size": [
        (64, 64),
        (96, 96)
    ],

    "hog_orientations": [
        9,
        12
    ],

    "pixels_per_cell": [
        (8, 8),
        (16, 16)
    ],

    "colour_bins": [
        8,
        16
    ],

    "image_normalization": [
        "none",
        "standard"
    ],


    # ------------------------------
    # FUSION PARAMETERS
    # ------------------------------

    "text_weight": [
        0.5,
        1.0
    ],

    "image_weight": [
        0.5,
        1.0
    ]

}


# Maintain a fixed parameter order.
PARAMETER_ORDER = list(SEARCH_SPACE.keys())


# ==================================================
# 3. SEARCH SPACE INFORMATION
# ==================================================

def get_search_space_size():

    total = 1

    for values in SEARCH_SPACE.values():

        total *= len(values)

    return total


# ==================================================
# 4. GENERATE DEFAULT CONFIGURATION
# ==================================================

def get_default_configuration():

    return {

        "lowercase": True,

        "stop_words": "english",

        "ngram_range": (1, 2),

        "max_text_features": 10000,

        "image_size": (64, 64),

        "hog_orientations": 9,

        "pixels_per_cell": (8, 8),

        "colour_bins": 8,

        "image_normalization": "none",

        "text_weight": 1.0,

        "image_weight": 1.0

    }


# ==================================================
# 5. VALIDATE CONFIGURATION
# ==================================================

def validate_configuration(config):

    if set(config.keys()) != set(SEARCH_SPACE.keys()):

        raise ValueError(
            "Configuration parameters do not match search space."
        )

    for parameter, allowed_values in SEARCH_SPACE.items():

        if config[parameter] not in allowed_values:

            raise ValueError(
                f"Invalid value for {parameter}: "
                f"{config[parameter]}"
            )

    return True


# ==================================================
# 6. GENERATE CONFIGURATION FROM CHOICES
# ==================================================

def build_configuration(choices):

    """
    choices:
        Dictionary containing parameter choices.

    Example:
        {
            "lowercase": True,
            "stop_words": None
        }

    Unspecified parameters use their first search-space value.
    """

    config = {}

    for parameter, allowed_values in SEARCH_SPACE.items():

        selected_value = choices.get(
            parameter,
            allowed_values[0]
        )

        if selected_value not in allowed_values:

            raise ValueError(
                f"Invalid choice for {parameter}: "
                f"{selected_value}"
            )

        config[parameter] = selected_value

    validate_configuration(config)

    return config


# ==================================================
# 7. GENERATE ALL CONFIGURATIONS
# ==================================================

def generate_all_configurations():

    """
    Generates every possible configuration.

    Useful for validating the search space and
    conducting small exhaustive-search experiments.
    """

    parameter_values = [
        SEARCH_SPACE[param]
        for param in PARAMETER_ORDER
    ]

    configurations = []

    for combination in itertools.product(
        *parameter_values
    ):

        config = dict(
            zip(
                PARAMETER_ORDER,
                combination
            )
        )

        configurations.append(config)

    return configurations


# ==================================================
# 8. CONFIGURATION SERIALIZATION
# ==================================================

def serialize_configuration(config):

    """
    Converts tuples and other values into
    JSON-compatible representations.
    """

    validate_configuration(config)

    return json.dumps(
        config,
        sort_keys=True,
        default=list
    )


# ==================================================
# 9. UNIQUE CONFIGURATION ID
# ==================================================

def get_configuration_id(config):

    """
    Generates a unique hash for each complete
    pipeline configuration.

    This ID will be used for feature caching
    and experiment tracking.
    """

    serialized = serialize_configuration(config)

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:20]


# ==================================================
# 10. PRINT CONFIGURATION
# ==================================================

def print_configuration(config):

    print("\nPipeline Configuration")
    print("-" * 45)

    for parameter, value in config.items():

        print(f"{parameter:25}: {value}")

    print("-" * 45)

    print(
        "Configuration ID:",
        get_configuration_id(config)
    )


# ==================================================
# 11. MAIN - TEST SEARCH SPACE
# ==================================================

if __name__ == "__main__":

    print("MCTS Pipeline Search Space")

    print("=" * 45)

    for parameter, values in SEARCH_SPACE.items():

        print(
            f"{parameter:25}: {values}"
        )

    print("\nTotal parameters:", len(SEARCH_SPACE))

    print(
        "Total possible configurations:",
        get_search_space_size()
    )

    default_config = get_default_configuration()

    print_configuration(default_config)

    all_configs = generate_all_configurations()

    print(
        "\nGenerated configurations:",
        len(all_configs)
    )