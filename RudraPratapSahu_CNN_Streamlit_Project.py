"""
Minor Project: CNN Image Classification (MNIST) + Streamlit Expense Tracker

Install : pip install tensorflow streamlit matplotlib
Part A  : python RudraPratapSahu_CNN_Streamlit_Project.py
Part B  : streamlit run RudraPratapSahu_CNN_Streamlit_Project.py
"""
import matplotlib
matplotlib.use("Agg")  # save plots as image files
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PART A - CNN IMAGE CLASSIFICATION
# ============================================================
def show_images(images, titles, filename):
    """Save up to 10 images in a 2 x 5 grid."""
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_history(history, metric, filename):
    """Plot training vs validation accuracy or loss."""
    plt.figure(figsize=(6, 3.5))
    epochs = range(1, len(history[metric]) + 1)
    plt.plot(epochs, history[metric], marker="o", label="Training")
    plt.plot(epochs, history["val_" + metric], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel(metric.title())
    plt.xticks(epochs)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def run_cnn():
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.keras.utils.set_random_seed(42)  # repeatable results

    # 1. Load and understand the data
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    print("Train:", x_train.shape, "Test:", x_test.shape, "Classes:", np.unique(y_train))
    show_images(x_train, [f"Label: {y}" for y in y_train[:10]], "samples.png")

    # 2. Preprocess: scale pixels to 0-1, add channel axis, one-hot labels
    x_train = x_train.astype("float32")[..., np.newaxis] / 255.0
    x_test = x_test.astype("float32")[..., np.newaxis] / 255.0
    y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)

    # 3. Build and train the CNN
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    history = model.fit(x_train, y_train_cat, epochs=5, batch_size=128,
                        validation_split=0.1, verbose=2).history
    plot_history(history, "accuracy", "accuracy.png")
    plot_history(history, "loss", "loss.png")

    # 4. Evaluate on unseen test data
    loss, accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}  Test loss: {loss:.4f}")

    # 5. Actual vs predicted labels (correct and incorrect)
    predicted = model.predict(x_test, verbose=0).argmax(axis=1)
    for name, index in (("correct", np.where(predicted == y_test)[0]),
                        ("incorrect", np.where(predicted != y_test)[0])):
        titles = [f"Actual {y_test[i]} | Pred {predicted[i]}" for i in index[:10]]
        show_images(x_test[index[:10]], titles, f"{name}.png")
    print("Wrong predictions:", int((predicted != y_test).sum()), "of", len(y_test))


# ============================================================
# PART B - STREAMLIT APP: EXPENSE TRACKER
# ============================================================
def run_app():
    import streamlit as st

    st.title("Expense Tracker")
    st.write("Set your monthly budget, then add expenses one by one.")

    expenses = st.session_state.setdefault("expenses", [])
    budget = st.number_input("Monthly budget (Rs.)", min_value=0.0, value=5000.0, step=500.0)

    with st.form("add_expense", clear_on_submit=True):
        name = st.text_input("Expense name")
        category = st.selectbox("Category", ["Food", "Travel", "Study", "Shopping", "Other"])
        amount = st.number_input("Amount (Rs.)", value=0.0, step=10.0)
        submitted = st.form_submit_button("Add expense")

    if submitted:  # invalid-input handling
        if not name.strip():
            st.error("Please enter an expense name.")
        elif amount <= 0:
            st.error("Amount must be greater than 0.")
        else:
            expenses.append({"Name": name.strip(), "Category": category, "Amount": amount})
            st.success("Expense added.")

    if not expenses:
        st.info("No expenses added yet.")
        return

    total = sum(e["Amount"] for e in expenses)
    left, right = st.columns(2)
    left.metric("Total spent", f"Rs. {total:,.2f}")
    right.metric("Remaining", f"Rs. {budget - total:,.2f}")
    if total > budget:
        st.warning("You have crossed your budget.")

    st.table(expenses)
    totals = {}
    for e in expenses:
        totals[e["Category"]] = totals.get(e["Category"], 0) + e["Amount"]
    st.subheader("Spending by category")
    st.bar_chart(totals)

    if st.button("Clear all"):
        expenses.clear()
        st.rerun()


# ============================================================
# MAIN - choose the part based on how the file is run
# ============================================================
if __name__ == "__main__":
    try:
        from streamlit.runtime import exists
        inside_streamlit = exists()
    except ImportError:
        inside_streamlit = False

    if inside_streamlit:
        run_app()
    else:
        run_cnn()
