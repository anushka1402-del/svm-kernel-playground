# 🧠 SVM Kernel Playground

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://svm-kernel-playground-bdpe97aw3rloyhzphye8rh.streamlit.app/)

An interactive visualizer for **Support Vector Machine** kernels.
Switch between Linear, RBF and Polynomial kernels and watch the decision boundary update in real time.

---

## 🎯 What this project does

Most SVM tutorials just show code. This project lets you **see** what's happening:

- Draw a decision boundary live by switching kernels
- Watch how **support vectors** (gold circles) define the boundary
- Understand why the **kernel trick** exists using 3 classic datasets
- Tune `C` and `gamma` and see their effect instantly

---

## 🧪 Three preset datasets

| Dataset | What it shows |
|---|---|
| **Linear (Blobs)** | A straight line is enough — linear kernel works perfectly |
| **Moons** | A straight line fails — RBF draws a curved boundary |
| **Circles** | The ultimate kernel trick demo — impossible to separate linearly |

These three datasets together tell the whole story of **why kernels exist.**

---

## ⚙️ Parameters you can tune

| Parameter | Effect |
|---|---|
| **Kernel** | Linear / RBF / Polynomial — changes what kind of boundary SVM can draw |
| **C** | High = narrow margin, fits tightly. Low = wide margin, more forgiving |
| **Gamma** | High = tight local boundary. Low = smooth broad boundary (RBF/Poly only) |
| **Degree** | Complexity of polynomial boundary (Poly only) |

---

## 💡 Key concept

**Support vectors** (gold circles) are the only training points that actually define the boundary.
If you removed every other point, the boundary would stay exactly the same.

This is what makes SVMs powerful — they ignore most of the data and focus only on the hardest, most informative points.

---

## 🚀 Run locally

```bash
# Clone the repo
git clone https://github.com/anushka1402-del/svm-kernel-playground.git
cd svm-kernel-playground

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## 🛠️ Tech stack

- [scikit-learn](https://scikit-learn.org/) — SVM training + datasets
- [Streamlit](https://streamlit.io/) — interactive web UI
- [Matplotlib](https://matplotlib.org/) — decision boundary plotting
- [NumPy](https://numpy.org/) — meshgrid computation

---

## 📚 What I learned

- How SVMs find the **maximum margin hyperplane**
- Why the **kernel trick** maps data into higher dimensions to make it linearly separable
- How `C` controls the **bias-variance tradeoff** in SVMs
- Why only **support vectors** matter — not the rest of the training data
- How to visualize ML decision boundaries using **meshgrid plotting**

---

## 👤 Author

Made by **Anushka** as a learning project to understand SVM internals visually.

[![GitHub](https://img.shields.io/badge/GitHub-anushka1402--del-181717?style=flat&logo=github)](https://github.com/anushka1402-del)