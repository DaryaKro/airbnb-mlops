import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.title('Airbnb')

# Загрузка файлов
baseline_file = st.file_uploader('Базовая выборка', type='csv')
current_file = st.file_uploader('Новая выборка', type='csv')

if baseline_file is not None and current_file is not None:

    baseline = pd.read_csv(baseline_file)['predicted_price']
    current = pd.read_csv(current_file)['predicted_price']

    st.subheader('Статистики')

    st.write('Базовая выборка', len(baseline))
    st.write('Новая выборка', len(current))

    stats = pd.DataFrame({
        'Базовая': baseline.describe(),
        'Новая': current.describe()
    })

    st.dataframe(stats.round(2))

    st.subheader('Распределение предсказаний')

    bins = np.histogram_bin_edges(
        pd.concat([baseline, current]), bins=20
    )

    fig, ax = plt.subplots()

    ax.hist(baseline, bins=bins, alpha=0.5,
            density=True, label='Базовая')

    ax.hist(current, bins=bins, alpha=0.5,
            density=True, label='Новая')

    ax.set_xlabel('Предсказанная цена')
    ax.set_ylabel('Плотность')
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Сравнение распределений')

    fig, ax = plt.subplots()

    ax.boxplot(
        [baseline, current],
        tick_labels=['Базовая', 'Новая']
    )

    ax.set_ylabel('Предсказанная цена')

    st.pyplot(fig)
    plt.close(fig)

    difference = current.mean() - baseline.mean()

    st.write(f'Разница средних {difference:.2f}')