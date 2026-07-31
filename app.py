import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from io import BytesIO
import re
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import xlsxwriter
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

warnings.filterwarnings('ignore')
pio.kaleido.scope.default_format = "png"

st.set_page_config(
    page_title="Metacore MS — Аналитическая платформа",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Metacore MS")
st.caption("Аналитическая платформа для управления запасами, дефицитом и прогнозированием")

# ------------------------------------------------------------
# 1. ПАРСИНГ ФАЙЛА (общий для всех модулей)
# ------------------------------------------------------------
def parse_file(file):
    df_raw = pd.read_excel(file, header=None, dtype=str)
    df_raw = df_raw.fillna('')
    start_indices = df_raw[df_raw[0].str.contains('Номенклатура', na=False)].index.tolist()
    if not start_indices:
        st.error("Не найдены блоки с 'Номенклатура'. Проверьте структуру.")
        return None
    end_indices = start_indices[1:] + [len(df_raw)]
    records = []
    for day_idx, (start, end) in enumerate(zip(start_indices, end_indices), start=1):
        header_row = df_raw.iloc[start]
        cities = {}
        for col_idx, val in header_row.items():
            val_str = str(val).strip()
            if 'LikeStore' in val_str or 'Like' in val_str:
                cities[val_str] = col_idx
        if not cities:
            continue
        data_rows = df_raw.iloc[start+2:end]
        data_rows = data_rows[~data_rows[0].str.contains('Итого', na=False)]
        for _, row in data_rows.iterrows():
            product_name = str(row[0]).strip()
            product_char = str(row[1]).strip()
            product = f"{product_name} | {product_char}" if product_char else product_name
            price = get_price(product)
            for city, col_start in cities.items():
                if col_start + 9 >= len(row):
                    continue
                sales_val = row[col_start + 1]
                stock_val = row[col_start + 5]
                try:
                    sales = float(sales_val) if sales_val not in ['', None] else 0.0
                except:
                    sales = 0.0
                try:
                    stock = float(stock_val) if stock_val not in ['', None] else 0.0
                except:
                    stock = 0.0
                records.append({
                    'day': day_idx,
                    'city': city,
                    'product': product,
                    'sales': sales,
                    'stock': stock,
                    'price': price
                })
    if not records:
        st.error("Не удалось извлечь данные.")
        return None
    df = pd.DataFrame(records)
    df['sales'] = df['sales'].astype(float)
    df['stock'] = df['stock'].astype(float)
    df['price'] = df['price'].astype(float)
    return df

def get_price(product_name):
    product_lower = product_name.lower()
    if 'eligant' in product_lower:
        return 2490
    if 'urban' in product_lower:
        return 2990
    if 'clair' in product_lower:
        return 2990
    if 'balance' in product_lower:
        return 3490
    if 'pulse' in product_lower:
        return 4490
    if 'powerbank' in product_lower:
        if '10 000' in product_lower or '10000' in product_lower:
            return 5990
        elif '5 000' in product_lower or '5000' in product_lower:
            return 4490
        else:
            return 5490
    return 0

# ------------------------------------------------------------
# 2. РАСЧЁТЫ ДЛЯ УПРАВЛЕНИЯ ЗАПАСАМИ (ABC, оборачиваемость, матрица)
# ------------------------------------------------------------
def calculate_abc_xyz(df, period_days):
    results = []
    for (city, product), group in df.groupby(['city', 'product']):
        total_sales = group['sales'].sum()
        last_stock = group.iloc[-1]['stock']
        avg_daily = total_sales / period_days if period_days > 0 else 0
        price = group.iloc[0]['price']
        if len(group) > 1:
            cv = group['sales'].std() / group['sales'].mean() * 100 if group['sales'].mean() > 0 else 0
        else:
            cv = 0
        if cv < 10:
            xyz = 'X'
        elif cv <= 25:
            xyz = 'Y'
        else:
            xyz = 'Z'
        turnover = total_sales / last_stock if last_stock > 0 else float('inf')
        results.append({
            'city': city,
            'product': product,
            'total_sales': total_sales,
            'last_stock': last_stock,
            'avg_daily': avg_daily,
            'cv': cv,
            'xyz': xyz,
            'turnover': turnover,
            'price': price
        })
    df_agg = pd.DataFrame(results)
    abc_list = []
    for city in df_agg['city'].unique():
        city_df = df_agg[df_agg['city'] == city].sort_values('total_sales', ascending=False)
        total_sales_city = city_df['total_sales'].sum()
        cum_sales = 0
        for idx, row in city_df.iterrows():
            cum_sales += row['total_sales']
            cum_perc = cum_sales / total_sales_city if total_sales_city > 0 else 0
            if cum_perc <= 0.8:
                abc = 'A'
            elif cum_perc <= 0.95:
                abc = 'B'
            else:
                abc = 'C'
            abc_list.append({'city': row['city'], 'product': row['product'], 'abc': abc})
    df_abc = pd.DataFrame(abc_list)
    df_agg = df_agg.merge(df_abc, on=['city', 'product'], how='left')
    df_agg['abc_xyz'] = df_agg['abc'] + df_agg['xyz']
    df_agg['is_non_moving'] = df_agg['total_sales'] == 0
    return df_agg

def build_order_matrix(df_agg, target_days):
    df_agg['to_order'] = np.ceil(np.maximum(df_agg['avg_daily'] * target_days - df_agg['last_stock'], 0))
    matrix = df_agg.pivot(index='product', columns='city', values='to_order').fillna(0)
    matrix['Итого'] = matrix.sum(axis=1)
    return matrix

# ------------------------------------------------------------
# 3. РАСЧЁТ ДЕФИЦИТА (по методу второй программы)
# ------------------------------------------------------------
def calculate_deficit(df):
    results = []
    for (city, product), group in df.groupby(['city', 'product']):
        available = group[group['stock'] > 0]
        if len(available) == 0:
            continue
        avg_demand = available['sales'].mean()
        if avg_demand <= 0:
            continue
        price = group.iloc[0]['price']
        for _, row in group.iterrows():
            day = row['day']
            stock = row['stock']
            deficit = avg_demand if stock == 0 else 0.0
            lost_revenue = deficit * price
            results.append({
                'city': city,
                'product': product,
                'day': day,
                'sales': row['sales'],
                'stock': stock,
                'avg_demand': avg_demand,
                'deficit': deficit,
                'price': price,
                'lost_revenue': lost_revenue
            })
    df_deficit = pd.DataFrame(results)
    if df_deficit.empty:
        return None, None
    total_deficit = df_deficit['deficit'].sum()
    total_lost = df_deficit['lost_revenue'].sum()
    by_product = df_deficit.groupby('product')['deficit'].sum().reset_index()
    by_city = df_deficit.groupby('city')['deficit'].sum().reset_index()
    lost_by_product = df_deficit.groupby('product')['lost_revenue'].sum().reset_index()
    lost_by_city = df_deficit.groupby('city')['lost_revenue'].sum().reset_index()
    days_with_deficit = df_deficit[df_deficit['deficit'] > 0].groupby('product')['day'].nunique().reset_index()
    days_with_deficit.columns = ['product', 'days_with_deficit']
    metrics = {
        'total_deficit': total_deficit,
        'total_lost_revenue': total_lost,
        'by_product': by_product,
        'by_city': by_city,
        'lost_by_product': lost_by_product,
        'lost_by_city': lost_by_city,
        'days_with_deficit': days_with_deficit
    }
    return df_deficit, metrics

# ------------------------------------------------------------
# 4. ПРОГНОЗИРОВАНИЕ
# ------------------------------------------------------------
def forecast_sales(df, product, city, forecast_steps=7):
    data = df[(df['product'] == product) & (df['city'] == city)].sort_values('day')
    if len(data) < 5:
        return None
    ts = data.set_index('day')['sales']
    try:
        model = ExponentialSmoothing(ts, trend=None, seasonal=None, initialization_method="estimated")
        fit = model.fit()
        forecast = fit.forecast(forecast_steps)
        return forecast
    except:
        return None

def predict_stockout(df, product, city, forecast_steps=7):
    data = df[(df['product'] == product) & (df['city'] == city)].sort_values('day')
    if len(data) < 5:
        return None
    last_stock = data.iloc[-1]['stock']
    forecast = forecast_sales(df, product, city, forecast_steps)
    if forecast is None:
        return None
    cum_sales = 0
    for i, sales in enumerate(forecast):
        cum_sales += sales
        if cum_sales >= last_stock:
            return i+1
    return None

# ------------------------------------------------------------
# 5. ЭКСПОРТ В PDF (исправлено)
# ------------------------------------------------------------
def generate_pdf_report(df_agg, matrix, deficit_metrics=None, forecast_data=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=24, alignment=1, spaceAfter=12)
    story.append(Paragraph("Metacore MS — Аналитический отчёт", title_style))
    story.append(Spacer(1, 0.25*inch))

    # ---- Часть 1: Управление запасами ----
    if df_agg is not None and not df_agg.empty:
        table_data = [["Товар", "Город", "Продажи", "Остаток", "ABC", "XYZ", "Рекомендация"]]
        for _, row in df_agg.head(20).iterrows():
            table_data.append([
                row['product'], row['city'], f"{row['total_sales']:.0f}",
                f"{row['last_stock']:.0f}", row['abc'], row['xyz'], row['abc_xyz']
            ])
        t = Table(table_data, colWidths=[1.2*inch, 0.8*inch, 0.6*inch, 0.6*inch, 0.5*inch, 0.5*inch, 0.8*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.grey),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 8),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.3*inch))

        fig = px.bar(df_agg.groupby('city')['total_sales'].sum().reset_index(),
                     x='city', y='total_sales', title="Продажи по городам")
        img_data = BytesIO()
        fig.write_image(img_data, format='png', scale=2)
        img_data.seek(0)
        story.append(Image(img_data, width=6*inch, height=3*inch))
        story.append(Spacer(1, 0.2*inch))

    # ---- Часть 2: Дефицит ----
    if deficit_metrics:
        story.append(PageBreak())
        story.append(Paragraph("Анализ дефицита и упущенной прибыли", styles['Heading2']))
        story.append(Spacer(1, 0.2*inch))

        # График дефицита по городам
        fig_city = px.bar(deficit_metrics['by_city'], x='city', y='deficit', title="Дефицит по городам")
        img_data2 = BytesIO()
        fig_city.write_image(img_data2, format='png', scale=2)
        img_data2.seek(0)
        story.append(Image(img_data2, width=6*inch, height=3*inch))
        story.append(Spacer(1, 0.2*inch))

        # График упущенной прибыли по городам
        fig_lost = px.bar(deficit_metrics['lost_by_city'], x='city', y='lost_revenue', title="Упущенная прибыль по городам")
        img_data3 = BytesIO()
        fig_lost.write_image(img_data3, format='png', scale=2)
        img_data3.seek(0)
        story.append(Image(img_data3, width=6*inch, height=3*inch))
        story.append(Spacer(1, 0.2*inch))

        # Таблица топ-10 товаров по дефициту
        top_products = deficit_metrics['by_product'].nlargest(10, 'deficit')
        if not top_products.empty:
            table_def = [["Товар", "Дефицит (шт)"]]
            for _, row in top_products.iterrows():
                table_def.append([row['product'], f"{row['deficit']:.0f}"])
            t_def = Table(table_def, colWidths=[3*inch, 1.5*inch])
            t_def.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.grey),
                ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0), (-1,0), 8),
                ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
            ]))
            story.append(t_def)

    # ---- Часть 3: Прогноз (если есть) ----
    if forecast_data:
        story.append(PageBreak())
        story.append(Paragraph("Прогноз спроса", styles['Heading2']))
        # здесь можно добавить график прогноза, если передан

    doc.build(story)
    buffer.seek(0)
    return buffer

# ------------------------------------------------------------
# 6. ЭКСПОРТ В EXCEL
# ------------------------------------------------------------
def export_excel_dashboard(df_agg, matrix, deficit_df=None):
    buffer = BytesIO()
    workbook = xlsxwriter.Workbook(buffer)
    
    # Лист ABC-XYZ
    if df_agg is not None and not df_agg.empty:
        ws1 = workbook.add_worksheet("ABC-XYZ")
        headers = ["Товар", "Город", "Продажи", "Остаток", "ABC", "XYZ", "Рекомендация", "Оборачиваемость"]
        for col, h in enumerate(headers):
            ws1.write(0, col, h)
        for r, (_, row) in enumerate(df_agg.iterrows(), start=1):
            ws1.write(r, 0, row['product'])
            ws1.write(r, 1, row['city'])
            ws1.write(r, 2, row['total_sales'])
            ws1.write(r, 3, row['last_stock'])
            ws1.write(r, 4, row['abc'])
            ws1.write(r, 5, row['xyz'])
            ws1.write(r, 6, row['abc_xyz'])
            ws1.write(r, 7, row['turnover'] if row['turnover'] != float('inf') else "∞")
        ws1.conditional_format('H2:H{0}'.format(len(df_agg)+1),
                              {'type': 'cell', 'criteria': 'between', 'minimum': 0, 'maximum': 1,
                               'format': workbook.add_format({'bg_color': '#FFC7CE'})})

    # Лист Матрица заказа
    if matrix is not None and not matrix.empty:
        ws2 = workbook.add_worksheet("Матрица заказа")
        cities = matrix.columns.tolist()
        for c, city in enumerate(cities, start=1):
            ws2.write(0, c, city)
        for r, product in enumerate(matrix.index, start=1):
            ws2.write(r, 0, product)
            for c, city in enumerate(cities, start=1):
                ws2.write(r, c, matrix.loc[product, city])

    # Лист Дефицит
    if deficit_df is not None and not deficit_df.empty:
        ws3 = workbook.add_worksheet("Дефицит")
        headers_def = ["Город", "Товар", "День", "Дефицит", "Упущенная прибыль"]
        for col, h in enumerate(headers_def):
            ws3.write(0, col, h)
        for r, (_, row) in enumerate(deficit_df.iterrows(), start=1):
            ws3.write(r, 0, row['city'])
            ws3.write(r, 1, row['product'])
            ws3.write(r, 2, row['day'])
            ws3.write(r, 3, row['deficit'])
            ws3.write(r, 4, row['lost_revenue'])

    workbook.close()
    buffer.seek(0)
    return buffer

# ------------------------------------------------------------
# 7. ОСНОВНОЙ ИНТЕРФЕЙС
# ------------------------------------------------------------
uploaded_file = st.file_uploader("📂 Загрузите Excel-файл с данными", type=["xlsx"])

if uploaded_file:
    with st.spinner("Загрузка и парсинг данных..."):
        df = parse_file(uploaded_file)
    if df is not None:
        st.success(f"✅ Данные загружены. {len(df)} записей, городов: {df['city'].nunique()}, товаров: {df['product'].nunique()}")

        st.sidebar.header("🔍 Фильтры и настройки")
        cities = sorted(df['city'].unique())
        selected_city = st.sidebar.selectbox("Выберите город для детального анализа", ["Все"] + cities)

        # Период отчётности
        report_period_days = st.sidebar.number_input(
            "Количество дней в выгрузке",
            min_value=1, max_value=365, value=30, step=1,
            help="Укажите, за сколько дней собраны данные в загруженном файле. Используется для расчёта среднедневных продаж."
        )

        tab1, tab2, tab3 = st.tabs(["📦 Управление запасами", "📉 Анализ дефицита", "🔮 Прогнозирование"])

        # ---------- ВКЛАДКА 1: УПРАВЛЕНИЕ ЗАПАСАМИ ----------
        with tab1:
            st.header("Управление запасами и ассортиментом")
            with st.spinner("Расчёт ABC-XYZ..."):
                df_agg = calculate_abc_xyz(df, report_period_days)
                if selected_city != "Все":
                    df_agg_city = df_agg[df_agg['city'] == selected_city]
                else:
                    df_agg_city = df_agg

                target_days = st.slider("Целевой период обеспечения (дней)", min_value=7, max_value=90, value=14, key="td1")
                matrix = build_order_matrix(df_agg, target_days)

                st.subheader("Анализ по товарам")
                st.dataframe(df_agg_city[['city','product','total_sales','last_stock','abc','xyz','abc_xyz','turnover','is_non_moving']], use_container_width=True)

                col1, col2, col3 = st.columns(3)
                total_products = len(df_agg_city)
                non_moving = df_agg_city['is_non_moving'].sum()
                col1.metric("Всего товаров", total_products)
                col2.metric("Неликвид (%)", f"{non_moving/total_products*100:.1f}%" if total_products>0 else "0%")
                col3.metric("Средняя оборач-ть", f"{df_agg_city['turnover'].mean():.2f}" if not df_agg_city.empty else "N/A")

                st.subheader("Сводная матрица заказа")
                st.dataframe(matrix, use_container_width=True)

                if not matrix.empty:
                    matrix_heat = matrix.drop(columns=['Итого'], errors='ignore')
                    fig_heat = px.imshow(matrix_heat, text_auto=True, aspect="auto", color_continuous_scale='Reds', title="Тепловая карта заказа по городам")
                    st.plotly_chart(fig_heat, use_container_width=True)

                col_exp1, col_exp2 = st.columns(2)
                with col_exp1:
                    pdf_buffer = generate_pdf_report(df_agg_city, matrix)
                    st.download_button("📄 Скачать PDF (запасы)", data=pdf_buffer, file_name="report_stock.pdf", mime="application/pdf")
                with col_exp2:
                    excel_buffer = export_excel_dashboard(df_agg_city, matrix)
                    st.download_button("📊 Скачать Excel (запасы)", data=excel_buffer, file_name="dashboard_stock.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # ---------- ВКЛАДКА 2: АНАЛИЗ ДЕФИЦИТА ----------
        with tab2:
            st.header("Анализ дефицита и упущенной прибыли")
            with st.spinner("Расчёт дефицита..."):
                df_deficit, metrics = calculate_deficit(df)
                if df_deficit is None:
                    st.warning("Нет данных для расчёта дефицита.")
                else:
                    # ---- Общие метрики ----
                    total_def = metrics['total_deficit']
                    total_lost = metrics['total_lost_revenue']
                    total_days = df_deficit['day'].nunique()
                    days_with_def = df_deficit[df_deficit['deficit'] > 0]['day'].nunique()
                    n_products = df_deficit['product'].nunique()
                    n_cities = df_deficit['city'].nunique()

                    col1, col2, col3, col4, col5 = st.columns(5)
                    col1.metric("Общий дефицит (шт)", f"{total_def:,.0f}")
                    col2.metric("Упущенная прибыль (руб.)", f"{total_lost:,.2f}")
                    col3.metric("Дней с дефицитом", f"{days_with_def} из {total_days}")
                    col4.metric("Товаров с дефицитом", f"{n_products}")
                    col5.metric("Городов", f"{n_cities}")

                    # ---- Фильтры для графиков (из второй программы) ----
                    st.sidebar.markdown("---")
                    st.sidebar.subheader("Фильтры для дефицита")
                    cities_def = sorted(df_deficit['city'].unique())
                    products_def = sorted(df_deficit['product'].unique())
                    selected_city_def = st.sidebar.selectbox("Город для детального анализа (дефицит)", ["Все"] + cities_def, key="city_def")
                    selected_product_def = st.sidebar.selectbox("Товар для детального графика (дефицит)", ["Все"] + products_def, key="prod_def")
                    top_n_heat = st.sidebar.slider("Количество товаров на тепловой карте", min_value=5, max_value=50, value=15, key="heat_slider")

                    # ---- Графики ----
                    st.subheader("🏙️ Дефицит по городам")
                    fig_city = px.bar(metrics['by_city'], x='city', y='deficit',
                                      title="Суммарный дефицит по городам (шт)",
                                      labels={'city': 'Город', 'deficit': 'Дефицит (шт)'},
                                      color='deficit', color_continuous_scale='Reds')
                    st.plotly_chart(fig_city, use_container_width=True)

                    st.subheader("💰 Упущенная прибыль по городам")
                    fig_lost_city = px.bar(metrics['lost_by_city'], x='city', y='lost_revenue',
                                           title="Упущенная прибыль по городам (руб.)",
                                           labels={'city': 'Город', 'lost_revenue': 'Упущенная прибыль (руб.)'},
                                           color='lost_revenue', color_continuous_scale='Reds')
                    st.plotly_chart(fig_lost_city, use_container_width=True)

                    st.subheader("📦 Дефицит по товарам (топ-10)")
                    top_products = metrics['by_product'].nlargest(10, 'deficit')
                    fig_prod = px.bar(top_products, x='deficit', y='product',
                                      orientation='h',
                                      title="Топ-10 товаров по дефициту (шт)",
                                      labels={'deficit': 'Дефицит (шт)', 'product': 'Товар'},
                                      color='deficit', color_continuous_scale='Reds')
                    fig_prod.update_layout(yaxis={'categoryorder': 'total ascending'})
                    st.plotly_chart(fig_prod, use_container_width=True)

                    st.subheader("📅 Количество дней с дефицитом по товарам")
                    days_def = metrics['days_with_deficit'].nlargest(15, 'days_with_deficit')
                    fig_days = px.bar(days_def, x='days_with_deficit', y='product',
                                      orientation='h',
                                      title="Топ-15 товаров по количеству дней с дефицитом",
                                      labels={'days_with_deficit': 'Дней с дефицитом', 'product': 'Товар'},
                                      color='days_with_deficit', color_continuous_scale='Oranges')
                    fig_days.update_layout(yaxis={'categoryorder': 'total ascending'})
                    st.plotly_chart(fig_days, use_container_width=True)

                    st.subheader("🔥 Тепловая карта дефицита (товары × города)")
                    heat_data = df_deficit.groupby(['product', 'city'])['deficit'].sum().reset_index()
                    top_products_heat = heat_data.groupby('product')['deficit'].sum().nlargest(top_n_heat).index
                    heat_data_filtered = heat_data[heat_data['product'].isin(top_products_heat)]
                    if not heat_data_filtered.empty:
                        pivot = heat_data_filtered.pivot(index='product', columns='city', values='deficit').fillna(0)
                        fig_heat = px.imshow(pivot, text_auto=True, aspect="auto",
                                             color_continuous_scale='Reds',
                                             title=f"Дефицит по товарам (топ-{top_n_heat}) и городам (шт)")
                        fig_heat.update_layout(height=600)
                        st.plotly_chart(fig_heat, use_container_width=True)
                    else:
                        st.info("Недостаточно данных для тепловой карты.")

                    st.subheader("📆 Дефицит по товарам в выбранном городе (по дням)")
                    city_for_daily = st.selectbox("Выберите город для отображения дефицита по дням", cities_def, key="daily_city")
                    df_city = df_deficit[df_deficit['city'] == city_for_daily]
                    if not df_city.empty:
                        pivot_daily = df_city.pivot(index='product', columns='day', values='deficit').fillna(0)
                        products_with_deficit = pivot_daily.sum(axis=1)
                        products_with_deficit = products_with_deficit[products_with_deficit > 0]
                        if len(products_with_deficit) > 0:
                            top_products_daily = products_with_deficit.nlargest(min(30, len(products_with_deficit))).index
                            pivot_daily = pivot_daily.loc[top_products_daily]
                        else:
                            st.warning(f"В городе {city_for_daily} нет дефицита ни по одному товару.")
                            pivot_daily = pd.DataFrame()
                        if not pivot_daily.empty:
                            pivot_daily['total'] = pivot_daily.sum(axis=1)
                            pivot_daily = pivot_daily.sort_values('total', ascending=False).drop(columns='total')
                            fig_daily_heat = px.imshow(pivot_daily, text_auto=True, aspect="auto",
                                                       color_continuous_scale='Reds',
                                                       title=f"Дефицит (шт) по дням – город {city_for_daily}",
                                                       labels={'product': 'Товар', 'day': 'День месяца', 'color': 'Дефицит (шт)'})
                            fig_daily_heat.update_layout(height=max(400, 30*len(pivot_daily)))
                            st.plotly_chart(fig_daily_heat, use_container_width=True)
                            non_zero = df_city[df_city['deficit'] > 0]
                            if not non_zero.empty:
                                st.subheader(f"📋 Дни с дефицитом в городе {city_for_daily}")
                                st.dataframe(non_zero[['product', 'day', 'deficit']].sort_values(['product', 'day']))
                        else:
                            st.info("Нет данных для отображения тепловой карты по дням.")
                    else:
                        st.warning(f"Нет данных для города {city_for_daily}.")

                    # ---- Детальный график по выбранному товару ----
                    if selected_product_def != "Все":
                        st.subheader(f"📉 Детальный график: {selected_product_def}")
                        filtered = df_deficit[df_deficit['product'] == selected_product_def]
                        if selected_city_def != "Все":
                            filtered = filtered[filtered['city'] == selected_city_def]
                            city_label = f" в городе {selected_city_def}"
                        else:
                            city_label = " (все города)"
                        if not filtered.empty:
                            daily = filtered.groupby('day').agg({
                                'stock': 'sum',
                                'deficit': 'sum',
                                'sales': 'sum'
                            }).reset_index()
                            fig_det = go.Figure()
                            fig_det.add_trace(go.Scatter(x=daily['day'], y=daily['stock'],
                                                         mode='lines+markers', name='Остаток'))
                            fig_det.add_trace(go.Scatter(x=daily['day'], y=daily['sales'],
                                                         mode='lines+markers', name='Продажи'))
                            fig_det.add_trace(go.Bar(x=daily['day'], y=daily['deficit'],
                                                     name='Дефицит', marker_color='red'))
                            fig_det.update_layout(title=f"Остатки, продажи и дефицит – {selected_product_def}{city_label}",
                                                  xaxis_title='День месяца', yaxis_title='Количество (шт)')
                            st.plotly_chart(fig_det, use_container_width=True)
                            st.dataframe(daily)
                        else:
                            st.warning("Нет данных для выбранного товара и города.")

                    # ---- Экспорт для дефицита ----
                    col_exp3, col_exp4 = st.columns(2)
                    with col_exp3:
                        pdf_buffer_def = generate_pdf_report(pd.DataFrame(), pd.DataFrame(), metrics)
                        st.download_button("📄 Скачать PDF (дефицит)", data=pdf_buffer_def, file_name="report_deficit.pdf", mime="application/pdf")
                    with col_exp4:
                        excel_buffer_def = export_excel_dashboard(pd.DataFrame(), pd.DataFrame(), df_deficit)
                        st.download_button("📊 Скачать Excel (дефицит)", data=excel_buffer_def, file_name="dashboard_deficit.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # ---------- ВКЛАДКА 3: ПРОГНОЗИРОВАНИЕ ----------
        with tab3:
            st.header("Прогнозирование спроса")
            if selected_city == "Все":
                st.warning("Для прогноза выберите конкретный город в фильтре слева.")
            else:
                products_in_city = df[df['city'] == selected_city]['product'].unique()
                if len(products_in_city) == 0:
                    st.warning("Нет товаров для выбранного города.")
                else:
                    selected_product = st.selectbox("Выберите товар", products_in_city)
                    if selected_product:
                        forecast_steps = st.slider("Глубина прогноза (дней)", 3, 14, 7)
                        forecast = forecast_sales(df, selected_product, selected_city, forecast_steps)
                        if forecast is not None:
                            data_hist = df[(df['product'] == selected_product) & (df['city'] == selected_city)].sort_values('day')
                            fig_fore = go.Figure()
                            fig_fore.add_trace(go.Scatter(x=data_hist['day'], y=data_hist['sales'], mode='lines+markers', name='История'))
                            last_day = data_hist['day'].max()
                            forecast_days = list(range(last_day+1, last_day+forecast_steps+1))
                            fig_fore.add_trace(go.Scatter(x=forecast_days, y=forecast, mode='lines+markers', name='Прогноз', line=dict(color='red')))
                            fig_fore.update_layout(title=f"Прогноз для {selected_product} в {selected_city}", xaxis_title='День', yaxis_title='Продажи, шт.')
                            st.plotly_chart(fig_fore, use_container_width=True)

                            stockout_day = predict_stockout(df, selected_product, selected_city, forecast_steps)
                            if stockout_day is not None:
                                st.info(f"📅 Товар закончится через {stockout_day} дней.")
                            else:
                                st.info("Не удалось определить дату исчерпания.")
                        else:
                            st.warning("Недостаточно данных для прогноза (нужно минимум 5 дней с продажами).")
    else:
        st.error("Ошибка парсинга файла.")
else:
    st.info("👈 Загрузите Excel-файл, чтобы начать.")
