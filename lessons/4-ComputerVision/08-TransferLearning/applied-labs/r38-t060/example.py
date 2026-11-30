
class MeanImputer:
    """Fill missing values using the mean learned from training data."""

    def __init__(self):
        self.mean_ = None

    def fit(self, training_data):
        """Calculate and store the mean using training data only."""

        valid_values = []

        for value in training_data:
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("Training values must be numbers or None.")

                valid_values.append(value)

        if not valid_values:
            raise ValueError("Training data must contain at least one number.")

        self.mean_ = sum(valid_values) / len(valid_values)
        return self

    def transform(self, data):
        """Replace missing values using the stored training mean."""

        if self.mean_ is None:
            raise ValueError("Imputer must be fitted before transform.")

        result = []

        for value in data:
            if value is None:
                result.append(self.mean_)
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("Values must be numbers or None.")

                result.append(value)

        return result


if __name__ == "__main__":
    training_data = [2, None, 4]
    validation_data = [100, None]

    imputer = MeanImputer()
    imputer.fit(training_data)

    print("Training data:", training_data)
    print("Learned training mean:", imputer.mean_)
    print("Validation data:", validation_data)
    print("Transformed validation data:", imputer.transform(validation_data))
