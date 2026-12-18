
import joblib

MODEL_PATH = "models/uav_collision_random_forest.joblib"

print("=" * 60)
print("SAVED MODEL DICTIONARY INSPECTION")
print("=" * 60)

data = joblib.load(MODEL_PATH)

print("\nLoaded object type:", type(data))
print("Dictionary keys:", list(data.keys()))

print("\n" + "=" * 60)
print("CONTENTS")
print("=" * 60)

for key, value in data.items():

    print(f"\nKEY: {key}")
    print("VALUE TYPE:", type(value))

    if hasattr(value, "n_estimators"):
        print("MODEL TYPE:", type(value).__name__)
        print("Estimators:", value.n_estimators)
        print("Features:", value.n_features_in_)

        if hasattr(value, "feature_names_in_"):
            print("Feature names:", list(value.feature_names_in_))

        print("Classes:", value.classes_)

    elif isinstance(value, (list, tuple)):
        print("VALUE:", value)

    elif isinstance(value, dict):
        print("NESTED KEYS:", list(value.keys()))

    else:
        print("VALUE:", repr(value)[:500])

print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)
