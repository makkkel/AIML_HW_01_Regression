from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Оценка автомобиля', layout='wide')
st.title('Оценка стоимости автомобиля')

@st.cache_resource
def load_artifact():
    with (ROOT / 'model.pickle').open('rb') as f:
        return pickle.load(f)

try:
    artifact = load_artifact()
    model = artifact['model']
    encoder = artifact['encoder']
    medians = pd.Series(artifact['medians'])
    cats = list(artifact['categorical_features'])
    nums = list(artifact['numerical_features'])
    features = list(artifact['feature_names'])
except Exception as exc:
    st.error(f'Не удалось загрузить model.pickle: {exc}')
    st.stop()

st.caption('Ridge + OneHotEncoder · учебная модель · доля прогнозов в пределах 10%: 24,60% (test)')

def prepare(frame):
    required = nums + cats
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f'Отсутствуют столбцы: {missing}')
    x = frame[required].copy().reset_index(drop=True)
    for c in nums + (['seats'] if 'seats' in cats else []):
        x[c] = pd.to_numeric(x[c].astype('string').str.split().str[0], errors='coerce')
    x = x.fillna(medians)
    if x.isna().any().any():
        raise ValueError(f'Не удалось заполнить пропуски: {x.columns[x.isna().any()].tolist()}')
    if not np.isfinite(x[nums + (['seats'] if 'seats' in cats else [])].to_numpy(dtype=float)).all():
        raise ValueError('Числовые признаки должны быть конечными числами.')
    for c in ['engine', 'seats']:
        if c in x:
            x[c] = x[c].astype(int)
    for c, known in zip(cats, encoder.categories_):
        unknown = x.loc[~x[c].isin(known), c].unique()
        if len(unknown):
            st.warning(f'{c}: неизвестные категории {list(unknown)[:8]}. При handle_unknown=ignore они кодируются нулями.')
    encoded = pd.DataFrame(encoder.transform(x[cats]), columns=encoder.get_feature_names_out(cats), index=x.index)
    final = pd.concat([x[nums], encoded], axis=1)
    if set(final.columns) != set(features):
        raise ValueError('Схема признаков не совпадает с сохранённой моделью.')
    final = final[features]
    # Только если при обучении применялся отдельный scaler ко всей итоговой матрице.
    if artifact.get('scaler') is not None:
        final = artifact['scaler'].transform(final)
    return final

def predict(frame):
    return model.predict(prepare(frame))

prediction_tab, eda_tab, weights_tab = st.tabs(['Прогноз', 'EDA', 'Коэффициенты'])
with prediction_tab:
    mode = st.radio('Режим ввода', ['Один автомобиль', 'CSV-файл'], horizontal=True)
    if mode == 'Один автомобиль':
        defaults = {'year': 2015, 'km_driven': 70000, 'mileage': 19.0, 'engine': 1500, 'max_power': 90.0}
        labels = {'year':'Год выпуска', 'km_driven':'Пробег, км', 'mileage':'Экономичность, км/л или км/кг', 'engine':'Объём двигателя, см³', 'max_power':'Мощность, bhp', 'seats':'Число мест', 'fuel':'Топливо', 'seller_type':'Тип продавца', 'transmission':'Коробка передач', 'owner':'Владельцы'}
        with st.form('car'):
            fields = {}
            cols = st.columns(2)
            for i, c in enumerate(nums):
                default = defaults.get(c, 0.0)
                fields[c] = cols[i % 2].number_input(labels.get(c,c), min_value=0 if isinstance(default,int) else 0.0, value=default)
            for i, (c, known) in enumerate(zip(cats, encoder.categories_)):
                options = known.tolist()
                fields[c] = cols[i % 2].selectbox(labels.get(c,c), options, index=options.index(5) if c=='seats' and 5 in options else 0)
            submit = st.form_submit_button('Предсказать стоимость', type='primary')
        if submit:
            try:
                value = float(predict(pd.DataFrame([fields]))[0])
                st.metric('Прогноз цены (в единицах датасета)', f'{value:,.0f}'.replace(',', ' '))
                if value < 0: st.warning('Отрицательный прогноз — ограничение линейной модели.')
            except Exception as exc: st.error(str(exc))
    else:
        st.write('Обязательные столбцы:', ', '.join(nums + cats))
        sample = pd.DataFrame([{**{c: {'year':2015,'km_driven':70000,'mileage':19,'engine':1500,'max_power':90}.get(c,0) for c in nums}, **{c: k.tolist()[0] for c,k in zip(cats,encoder.categories_)}}])
        st.download_button('Скачать пример CSV', sample.to_csv(index=False).encode(), 'example.csv', 'text/csv')
        upload = st.file_uploader('Загрузите CSV', type=['csv'])
        if upload is not None:
            try:
                df = pd.read_csv(upload)
                if df.empty: raise ValueError('CSV не содержит строк.')
                result = df.copy()
                result['predicted_price'] = predict(df)
                st.dataframe(result, use_container_width=True)
                if (result['predicted_price'] < 0).any(): st.warning('Есть отрицательные прогнозы.')
                st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
            except Exception as exc: st.error(str(exc))

@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / 'eda_train.csv')

with eda_tab:
    st.subheader('Исследовательский анализ тренировочной выборки')
    if not (ROOT / 'eda_train.csv').exists():
        st.warning('Добавьте eda_train.csv, экспортированный из предобработанного df_train в ноутбуке.')
    else:
        try:
            df = load_eda()
            st.caption(f'Объектов: {len(df):,}')
            a,b = st.columns(2)
            fig, ax = plt.subplots(figsize=(7,4))
            sns.histplot(df['selling_price'], bins=50, ax=ax)
            ax.set_title('Распределение цены'); ax.ticklabel_format(style='plain', axis='x')
            a.pyplot(fig); plt.close(fig)
            fig, ax = plt.subplots(figsize=(7,4))
            sns.scatterplot(data=df, x='max_power', y='selling_price', alpha=.3, s=12, ax=ax)
            ax.set_title('Цена и мощность'); ax.ticklabel_format(style='plain', axis='y')
            b.pyplot(fig); plt.close(fig)
            fig, ax = plt.subplots(figsize=(8,5))
            sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
            ax.set_title('Корреляции Пирсона'); st.pyplot(fig); plt.close(fig)
            if 'name' in df:
                df = df.assign(brand=df['name'].str.split().str[0])
            if 'brand' in df:
                top = df['brand'].value_counts().head(15)
                data = df[df['brand'].isin(top.index)]
                order = data.groupby('brand')['selling_price'].median().sort_values().index
                fig, ax = plt.subplots(figsize=(11,6))
                sns.boxplot(data=data, y='brand', x='selling_price', order=order, ax=ax)
                ax.set_yticks(range(len(order)), labels=[f'{c} (n={top[c]})' for c in order]); ax.ticklabel_format(style='plain', axis='x')
                ax.set_title('Цена по маркам (15 наиболее частых)'); st.pyplot(fig); plt.close(fig)
        except Exception as exc: st.error(f'Ошибка построения EDA: {exc}')

with weights_tab:
    st.subheader('Коэффициенты Ridge')
    try:
        estimator = model.best_estimator_ if hasattr(model, 'best_estimator_') else model
        estimator = estimator.steps[-1][1] if hasattr(estimator, 'steps') else estimator
        coef = pd.Series(np.asarray(estimator.coef_).ravel(), index=features, name='coefficient')
        coef = coef.reindex(coef.abs().sort_values().index)
        fig, ax = plt.subplots(figsize=(9,max(5,len(coef)*.3)))
        ax.barh(coef.index, coef.values, color=['#b94b4b' if v<0 else '#397ca5' for v in coef])
        ax.axvline(0,color='gray',linewidth=.8); ax.set_xlabel('Коэффициент'); ax.ticklabel_format(style='plain',axis='x'); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.dataframe(coef.to_frame(), use_container_width=True)
        st.caption('Знак показывает направление изменения прогноза при прочих равных. Модули весов признаков разных масштабов нельзя напрямую сравнивать как важность.')
    except Exception as exc: st.error(f'Не удалось отобразить коэффициенты: {exc}')
