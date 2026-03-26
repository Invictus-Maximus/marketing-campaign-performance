# ============================================================
# PROYECTO 2: Análisis de Performance de Campañas Digitales

# Autor: Víctor Bancayán Capuñay

# Dataset: Digital Marketing Campaign — Kaggle

# Objetivo: Calcular ROI, CAC y ROAS por canal y campaña,
#            e identificar qué segmentos convierten mejor

# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (13, 6)
sns.set_style("whitegrid")
sns.set_palette("Set2")

# ── Carga ────────────────────────────────────────────────────
df = pd.read_csv('digital_marketing_campaign_dataset.csv')

print(f"Shape: {df.shape}")
print(f"\nColumnas:\n{df.columns.tolist()}")
print(f"\nTipos de datos:\n{df.dtypes}")
print(f"\nVista previa:\n{df.head(3)}")




# ============================================================
# PASO 2: Limpieza, renombre y validaciones de negocio
# ============================================================

df_clean = df.copy()


# ── 2.1 Verificación de nulos y duplicados ───────────────────
print("Nulos por columna:")
print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])

print(f"\nDuplicados: {df_clean.duplicated().sum()}")
df_clean.drop_duplicates(inplace=True)


# ── 2.2 Estandarizar nombres de columna ──────────────────────
# Minúsculas + sin espacios = buena práctica siempre
df_clean.columns = (df_clean.columns
                    .str.strip()
                    .str.lower()
                    .str.replace(' ', '_')
                    .str.replace(r'[^a-z0-9_]', '', regex=True))

print(f"\nColumnas limpias:\n{df_clean.columns.tolist()}")



# ── 2.3 Validaciones de negocio ──────────────────────────────
# Regla: no puede haber conversiones sin clics
# Regla: no puede haber gasto <= 0
if 'conversionrate' in df_clean.columns:
    invalidos_conv = df_clean[df_clean['conversionrate'] < 0]
    print(f"\nRegistros con tasa de conversión negativa: {len(invalidos_conv)}")

if 'advertisingcost' in df_clean.columns:
    invalidos_gasto = df_clean[df_clean['advertisingcost'] <= 0]
    print(f"Registros con gasto inválido (<=0): {len(invalidos_gasto)}")
    df_clean = df_clean[df_clean['advertisingcost'] > 0]

print(f"\nShape después de limpieza: {df_clean.shape}")
print(f"\nEstadísticas descriptivas clave:")
print(df_clean.describe().round(2))




# ============================================================
# PASO 3: Construcción de KPIs de marketing
#
# CTR   = Clics / Impresiones           → qué tan atractivo es el anuncio
# CPC   = Gasto / Clics                 → cuánto cuesta cada clic
# CPL   = Gasto / Leads generados       → costo por prospecto
# CAC   = Gasto / Conversiones          → costo por cliente adquirido
# ROAS  = Ingresos / Gasto              → retorno por cada $ invertido
# ROI   = (Ingresos - Gasto) / Gasto    → rentabilidad neta
# ============================================================

# Ajusta estos nombres si tu dataset usa nombres distintos
# Ejecuta df_clean.columns para ver los nombres exactos
print("Columnas del dataset:", df_clean.columns)
col_gasto      = 'adspend'               # gasto en publicidad
col_clics      = 'clickthroughrate'      # tasa de clics
col_conv       = 'conversionrate'        # tasa de conversión
col_ingresos   = 'websitevisits'         # proxy de ingresos si no hay columna directa
col_canal      = 'campaignchannel'       # canal (social, email, search, etc.)
col_campaña    = 'campaigntype'          # tipo de campaña
col_segmento   = 'gender'               # segmento demográfico (no hay 'customersegment' en este dataset)

# ── CTR ya viene como tasa en este dataset ───────────────────
df_clean['ctr_pct'] = (df_clean[col_clics] * 100).round(2)

# ── CPC: costo por clic ──────────────────────────────────────
df_clean['cpc'] = np.where(
    df_clean[col_clics] > 0,
    df_clean[col_gasto] / (df_clean[col_clics] * 100 + 1),  # evitar división por 0
    np.nan
).round(2)

# ── Conversiones reales (columna binaria del dataset) ───────
df_clean['conversiones_est'] = df_clean['conversion'].astype(int)

# ── CAC: costo de adquisición por cliente ────────────────────
df_clean['cac'] = np.where(
    df_clean['conversiones_est'] > 0,
    df_clean[col_gasto] / df_clean['conversiones_est'],
    np.nan
).round(2)

# ── ROAS (asumimos ingreso promedio por conversión = $50 proxy)
INGRESO_POR_CONVERSION = 500  # ajusta según tu dataset o industria
df_clean['ingresos_est'] = df_clean['conversiones_est'] * INGRESO_POR_CONVERSION
df_clean['roas'] = np.where(
    df_clean[col_gasto] > 0,
    df_clean['ingresos_est'] / df_clean[col_gasto],
    np.nan
).round(2)

# ── ROI ──────────────────────────────────────────────────────
df_clean['roi_pct'] = np.where(
    df_clean[col_gasto] > 0,
    ((df_clean['ingresos_est'] - df_clean[col_gasto]) / df_clean[col_gasto] * 100),
    np.nan
).round(2)

# ── Clasificación de campañas por rentabilidad ───────────────
def clasificar_roi(roi):
    if pd.isna(roi):    return 'Sin datos'
    if roi >= 100:      return '🟢 Excelente (>100%)'
    if roi >= 50:       return '🟡 Bueno (50-100%)'
    if roi >= 0:        return '🟠 Neutro (0-50%)'
    return              '🔴 Pérdida (<0%)'

df_clean['roi_categoria'] = df_clean['roi_pct'].apply(clasificar_roi)

print("KPIs calculados exitosamente:")
print(df_clean[['ctr_pct', 'cpc', 'cac', 'roas', 'roi_pct', 
                 'roi_categoria']].describe().round(2))




                 # ============================================================
# PASO 4: Visualizaciones que responden preguntas de negocio
# ============================================================



fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Performance de Campañas Digitales — Análisis de ROI y Conversiones',
             fontsize=15, fontweight='bold')



# ── Gráfico 1: ROI promedio por canal ────────────────────────
roi_canal = df_clean.groupby(col_canal)['roi_pct'].mean().sort_values(ascending=False)
colors_roi = ['#2ECC71' if v >= 50 else '#F39C12' if v >= 0 else '#E74C3C' 
              for v in roi_canal.values]
roi_canal.plot(kind='bar', ax=axes[0,0], color=colors_roi, edgecolor='white')
axes[0,0].set_title('ROI Promedio por Canal (%)', fontweight='bold')
axes[0,0].set_ylabel('ROI (%)')
axes[0,0].axhline(y=0, color='black', linewidth=0.8, linestyle='--')
axes[0,0].tick_params(axis='x', rotation=30)
for i, v in enumerate(roi_canal.values):
    axes[0,0].text(i, v + 1, f'{v:.0f}%', ha='center', fontsize=9, fontweight='bold')



# ── Gráfico 2: CAC por tipo de campaña ───────────────────────
cac_camp = df_clean.groupby(col_campaña)['cac'].median().sort_values()
cac_camp.plot(kind='barh', ax=axes[0,1], color='#3498DB', edgecolor='white')
axes[0,1].set_title('CAC Mediano por Tipo de Campaña (USD)', fontweight='bold')
axes[0,1].set_xlabel('CAC (USD) — menor es mejor')
for i, v in enumerate(cac_camp.values):
    axes[0,1].text(v + 0.1, i, f'${v:.1f}', va='center', fontsize=9)



# ── Gráfico 3: Distribución de ROAS ──────────────────────────
roas_vals = df_clean['roas'].dropna()
axes[0,2].hist(roas_vals, bins=40, color='#9B59B6', edgecolor='white', alpha=0.8)
axes[0,2].axvline(x=1, color='red', linestyle='--', linewidth=1.5, label='ROAS = 1 (punto de equilibrio)')
axes[0,2].axvline(x=4, color='green', linestyle='--', linewidth=1.5, label='ROAS = 4 (benchmark industria)')
axes[0,2].set_title('Distribución de ROAS', fontweight='bold')
axes[0,2].set_xlabel('ROAS')
axes[0,2].legend(fontsize=8)



# ── Gráfico 4: Tasa de conversión por segmento ───────────────
conv_seg = df_clean.groupby(col_segmento)[col_conv].mean() * 100
conv_seg.sort_values(ascending=False).plot(kind='bar', ax=axes[1,0],
                                            color='#E67E22', edgecolor='white')
axes[1,0].set_title('Tasa de Conversión por Segmento (%)', fontweight='bold')
axes[1,0].set_ylabel('Tasa de Conversión (%)')
axes[1,0].tick_params(axis='x', rotation=30)



# ── Gráfico 5: Gasto vs. Conversiones (scatter por canal) ────
canales = df_clean[col_canal].unique()
palette = sns.color_palette("Set2", len(canales))
for i, canal in enumerate(canales):
    subset = df_clean[df_clean[col_canal] == canal]
    axes[1,1].scatter(subset[col_gasto], subset['conversiones_est'],
                      alpha=0.4, label=canal, color=palette[i], s=15)
axes[1,1].set_title('Gasto Publicitario vs. Conversiones por Canal', fontweight='bold')
axes[1,1].set_xlabel('Gasto (USD)')
axes[1,1].set_ylabel('Conversiones estimadas')
axes[1,1].legend(fontsize=8)



# ── Gráfico 6: Clasificación ROI (pie/donut) ─────────────────
roi_dist = df_clean['roi_categoria'].value_counts()
colors_pie = ['#2ECC71', '#F39C12', '#E67E22', '#E74C3C', '#BDC3C7']
wedges, texts, autotexts = axes[1,2].pie(
    roi_dist.values, labels=roi_dist.index,
    autopct='%1.1f%%', colors=colors_pie[:len(roi_dist)],
    startangle=90, pctdistance=0.82)
axes[1,2].set_title('Distribución de Campañas por Categoría de ROI', fontweight='bold')

plt.tight_layout()
plt.savefig('eda_marketing_campaigns.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Gráfico guardado.")




# ============================================================
# PASO 5: Heatmap de conversión canal vs. segmento
#         ¿qué canal funciona mejor para qué cliente?
#           Social Media funciona mejor para hombres que para mujeres, mientras que 
#           Canal Referral funciona menos para hombres y el Email y SEO funciona menos para mujeres
# ============================================================

pivot_conv = df_clean.pivot_table(
    values=col_conv,
    index=col_canal,
    columns=col_segmento,
    aggfunc='mean'
) * 100

pivot_roi = df_clean.pivot_table(
    values='roi_pct',
    index=col_canal,
    columns=col_campaña,
    aggfunc='mean'
)

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Heatmap 1: Tasa de conversión canal × segmento
sns.heatmap(pivot_conv, annot=True, fmt='.1f', cmap='YlGn',
            ax=axes[0], linewidths=0.5,
            cbar_kws={'label': 'Tasa de Conversión (%)'})
axes[0].set_title('Tasa de Conversión (%)\nCanal × Segmento de Cliente',
                  fontweight='bold')
axes[0].set_xlabel('Segmento')
axes[0].set_ylabel('Canal')

# Heatmap 2: ROI promedio canal × tipo de campaña
sns.heatmap(pivot_roi, annot=True, fmt='.0f', cmap='RdYlGn',
            ax=axes[1], linewidths=0.5, center=0,
            cbar_kws={'label': 'ROI (%)'})
axes[1].set_title('ROI Promedio (%)\nCanal × Tipo de Campaña',
                  fontweight='bold')
axes[1].set_xlabel('Tipo de Campaña')
axes[1].set_ylabel('Canal')

plt.suptitle('Matriz de Performance — Canal × Segmento/Campaña',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('matriz_performance_marketing.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Matriz guardada.")

# ── Insight automático: mejor y peor combinación ─────────────
mejor_combo = pivot_conv.stack().idxmax()
peor_combo  = pivot_conv.stack().idxmin()
print(f"\n🏆 Mejor combinación Canal-Segmento: {mejor_combo[0]} → {mejor_combo[1]}"
      f" ({pivot_conv.stack().max():.1f}% conversión)")
print(f"⚠️  Peor combinación Canal-Segmento : {peor_combo[0]} → {peor_combo[1]}"
      f" ({pivot_conv.stack().min():.1f}% conversión)")





      # ============================================================
# PASO 6: Exportar datasets estructurados para Power BI
# ============================================================


# Dataset principal con todos los KPIs
df_clean.to_csv('marketing_campaigns_clean.csv', index=False, encoding='utf-8-sig')


# Resumen agregado por canal (para gráficos de barras en PBI)
resumen_canal = df_clean.groupby(col_canal).agg(
    campañas=('roi_pct', 'count'),
    gasto_total=(col_gasto, 'sum'),
    conversiones_total=('conversiones_est', 'sum'),
    ctr_promedio=('ctr_pct', 'mean'),
    cac_mediano=('cac', 'median'),
    roas_promedio=('roas', 'mean'),
    roi_promedio=('roi_pct', 'mean')
).round(2).reset_index()
resumen_canal.to_csv('marketing_resumen_canal.csv', index=False, encoding='utf-8-sig')


# Resumen por tipo de campaña
resumen_campaña = df_clean.groupby(col_campaña).agg(
    gasto_total=(col_gasto, 'sum'),
    conversiones_total=('conversiones_est', 'sum'),
    roi_promedio=('roi_pct', 'mean'),
    roas_promedio=('roas', 'mean'),
    cac_mediano=('cac', 'median')
).round(2).reset_index()
resumen_campaña.to_csv('marketing_resumen_campaña.csv', index=False, encoding='utf-8-sig')


# KPI cards para Power BI
kpis_mkt = pd.DataFrame({
    'KPI': ['Total Campañas', 'Gasto Total (USD)', 'Conversiones Totales',
            'ROAS Promedio', 'ROI Promedio (%)', 'CAC Mediano (USD)'],
    'Valor': [
        len(df_clean),
        round(df_clean[col_gasto].sum(), 0),
        int(df_clean['conversiones_est'].sum()),
        round(df_clean['roas'].mean(), 2),
        round(df_clean['roi_pct'].mean(), 1),
        round(df_clean['cac'].median(), 2)
    ]
})
kpis_mkt.to_csv('marketing_kpis_summary.csv', index=False, encoding='utf-8-sig')

print("✅ Archivos exportados:")
print("   → marketing_campaigns_clean.csv")
print("   → marketing_resumen_canal.csv")
print("   → marketing_resumen_campaña.csv")
print("   → marketing_kpis_summary.csv")

