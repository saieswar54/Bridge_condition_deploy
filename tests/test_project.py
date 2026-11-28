import pandas as pd

from train_model import FEATURES, TARGET, load_dataset


def test_training_data_has_expected_features_and_both_labels():
    data = load_dataset()
    assert list(data.columns) == FEATURES + [TARGET]
    assert set(data[TARGET].unique()) == {0, 1}
    assert not data[FEATURES].isna().any().any()


def test_model_accepts_unknown_categories():
    from sklearn.naive_bayes import GaussianNB
    from train_model import build_pipeline

    data = load_dataset()
    model = build_pipeline(GaussianNB()).fit(data[FEATURES], data[TARGET])
    sample = pd.DataFrame(
        [{"age_of_bridge": 25, "traffic_volume": 1000,
          "material_type": "New Material", "maintenance_level": "Quarterly"}]
    )
    prediction = model.predict(sample)
    assert len(prediction) == 1
    assert int(prediction[0]) in {0, 1}
