import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import io
import os
import plotly.graph_objects as go  # 新增：导入Plotly用于折线图


# ===================== 页面基础配置 =====================
st.set_page_config(
    page_title="上市公司数字化转型指数（1999-2023全周期）",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 页面标题与说明（新增行业对比功能说明）
st.title("📊 上市公司数字化转型指数分析平台")
st.markdown("### 1999-2023全周期版（融合词频+传统指标+行业对比）")
st.markdown("---")
st.markdown("""
**核心功能**：
1. 自动加载并合并3个时间段数据（1999-2007、2008-2015、2016-2023）
2. 融合词频指标（如数字化、人工智能等关键词）与传统指标（如研发投入）
3. PCA主成分分析构造统一数字化转型指数
4. 支持年份/企业筛选、年度统计趋势展示
5. **新增：行业对比分析（企业vs行业vs全市场+多行业趋势对比）**
6. 导出全周期完整数据（Excel格式）
""")
st.markdown("---")


# ===================== 全局配置与初始化（新增行业数据路径） =====================
# 核心关键列（必须存在于所有文件中）
REQUIRED_COLS = ["股票代码", "企业名称", "年份"]
# 1. 原有指数数据文件配置
FILE_CONFIG = [
    {"name": "E:\\1999-2007\\Excel词频汇总99-23\\99-07年汇总.xlsx", "period": "1999-2007"},
    {"name": "E:\\1999-2007\\Excel词频汇总99-23\\08-15年汇总.xlsx", "period": "2008-2015"},
    {"name": "E:\\1999-2007\\Excel词频汇总99-23\\16-23年汇总.xlsx", "period": "2016-2023"}
]
# 2. 新增：行业数据文件配置（用户上传的文件，需放在同一目录）
INDUSTRY_FILE = "E:\\1999-2007\\Excel词频汇总99-23\\上市公司年度行业代码至2021.xlsx"
# 词频相关列关键词
WORD_FREQ_KEYWORDS = ["词频", "数字化", "人工智能", "AI", "大数据", "云计算", "区块链", "物联网", "技术", "信息", "智能"]

# 会话状态初始化（新增：存储行业数据、带行业的指数数据）
if "loaded_files" not in st.session_state:
    st.session_state["loaded_files"] = []
if "full_cycle_data" not in st.session_state:
    st.session_state["full_cycle_data"] = None
if "full_cycle_index" not in st.session_state:
    st.session_state["full_cycle_index"] = None
if "full_cycle_index_with_industry" not in st.session_state:  # 新增：带行业信息的指数数据
    st.session_state["full_cycle_index_with_industry"] = None
if "industry_data" not in st.session_state:  # 新增：存储预处理后的行业数据
    st.session_state["industry_data"] = None
if "pca_summary_cycle" not in st.session_state:
    st.session_state["pca_summary_cycle"] = None
if "word_freq_cols" not in st.session_state:
    st.session_state["word_freq_cols"] = []
if "traditional_cols" not in st.session_state:
    st.session_state["traditional_cols"] = []
if "base_median_dict" not in st.session_state:
    st.session_state["base_median_dict"] = {}


# ===================== 工具函数（新增：行业数据预处理） =====================
def preprocess_industry_data(industry_file_path):
    """
    预处理行业数据：统一股票代码格式、补全2022-2023年数据
    """
    # 1. 读取行业数据
    try:
        df = pd.read_excel(industry_file_path)
    except Exception as e:
        st.error(f"❌ 加载行业数据失败：{str(e)}")
        return None
    
    # 2. 统一股票代码为6位字符串（解决格式不统一问题）
    df["股票代码"] = df["股票代码简称"].astype(str).str.strip().str.zfill(6)
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    
    # 3. 补全2022-2023年行业数据（复用2021年数据，因行业分类变动小）
    max_industry_year = 2021  # 原始行业数据最大年份
    new_industry_rows = []
    for code in df["股票代码"].unique():
        # 获取该股票2021年的行业数据
        code_2021_data = df[(df["股票代码"] == code) & (df["年份"] == max_industry_year)]
        if not code_2021_data.empty:
            base_row = code_2021_data.iloc[0].copy()
            # 生成2022、2023年数据
            for year in [2022, 2023]:
                new_row = base_row.copy()
                new_row["年份"] = year
                new_industry_rows.append(new_row)
    
    # 4. 合并原始数据与补全数据
    new_industry_df = pd.DataFrame(new_industry_rows)
    df = pd.concat([df, new_industry_df], ignore_index=True)
    
    # 5. 保留核心列（股票代码、年份、行业名称）
    df = df[["股票代码", "年份", "行业名称"]].drop_duplicates(subset=["股票代码", "年份"])
    return df


# ===================== 第一步：文件加载与校验（新增行业数据加载） =====================
st.subheader("1. 📁 数据文件加载与校验")

# 检查文件是否存在（含行业数据）
file_exist_status = []
# 1. 检查原有3个指数文件
for config in FILE_CONFIG:
    file_path = config["name"]
    exist = os.path.exists(file_path)
    file_exist_status.append({
        "period": config["period"],
        "file_name": file_path.split("\\")[-1],
        "exist": exist,
        "type": "指数数据"
    })
# 2. 检查新增的行业数据文件
industry_exist = os.path.exists(INDUSTRY_FILE)
file_exist_status.append({
    "period": "2016-2023（补全至2023）",
    "file_name": INDUSTRY_FILE.split("\\")[-1],
    "exist": industry_exist,
    "type": "行业数据"
})

# 展示文件存在状态（调整布局为2列，适配新增的行业文件）
col1, col2 = st.columns(2)
for i, status in enumerate(file_exist_status):
    with col1 if i % 2 == 0 else col2:
        if status["exist"]:
            st.success(f"✅ {status['type']} [{status['period']}]\n{status['file_name']}")
        else:
            st.error(f"❌ {status['type']} [{status['period']}]\n{status['file_name']}\n（文件不存在）")

# 加载所有存在的文件（含行业数据）
loaded_files = []
all_numeric_cols = []
base_median_dict = {}
# 1. 先加载行业数据（预处理后存入会话状态）
if industry_exist:
    industry_data = preprocess_industry_data(INDUSTRY_FILE)
    if industry_data is not None:
        st.session_state["industry_data"] = industry_data
        st.success(f"✅ 行业数据预处理完成（覆盖1999-2023年，共{len(industry_data)}条记录）")
    else:
        st.warning("⚠️ 行业数据预处理失败，后续行业对比功能不可用")
else:
    st.warning("⚠️ 行业数据文件不存在，后续行业对比功能不可用")

# 2. 加载原有3个指数文件（逻辑不变）
if all([status["exist"] for status in file_exist_status[:3]]):  # 前3个是指数文件
    with st.spinner("🔄 正在加载并校验3个时间段指数数据..."):
        for config in FILE_CONFIG:
            file_path = config["name"]
            period = config["period"]
            try:
                df = pd.read_excel(file_path)
                
                # 校验关键列
                missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
                if missing_cols:
                    st.warning(f"⚠️ {period}文件缺失关键列：{', '.join(missing_cols)}，跳过该文件")
                    continue
                
                # 初步数据清洗
                df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
                df["股票代码"] = df["股票代码"].astype(str).str.strip().str.zfill(6)  # 统一股票代码格式
                df = df.dropna(subset=REQUIRED_COLS)
                
                # 提取数值列
                numeric_cols = [
                    col for col in df.columns 
                    if col not in REQUIRED_COLS 
                    and df[col].dtype in [np.float64, np.int64]
                ]
                all_numeric_cols.extend(numeric_cols)
                
                # 基准文件（2016-2023）计算非词频列中位数
                if period == "2016-2023":
                    base_word_freq_cols = [col for col in numeric_cols if any(keyword in col for keyword in WORD_FREQ_KEYWORDS)]
                    base_traditional_cols = [col for col in numeric_cols if col not in base_word_freq_cols]
                    for col in base_traditional_cols:
                        base_median_dict[col] = df[col].median()
                
                loaded_files.append({
                    "period": period,
                    "data": df,
                    "numeric_cols": numeric_cols
                })
            except Exception as e:
                st.error(f"❌ 加载{period}文件失败：{str(e)}")
        
        # 存储加载结果
        st.session_state["loaded_files"] = loaded_files
        st.session_state["base_median_dict"] = base_median_dict
        
        if len(loaded_files) == 3:
            st.success("🎉 3个时间段指数数据均加载成功！")
        else:
            st.warning(f"⚠️ 仅加载成功{len(loaded_files)}个指数文件，需3个全部加载才能继续")
else:
    st.error("❌ 请确认3个指数文件的路径与代码中配置一致！")

st.markdown("---")


# ===================== 第二步：全周期数据合并与融合（逻辑不变） =====================
st.subheader("2. 🔗 全周期数据合并与指标融合")

full_cycle_data = None
if len(loaded_files) == 3:
    with st.spinner("🔄 正在合并1999-2023全周期数据（含词频指标融合）..."):
        base_df = loaded_files[2]["data"]  # 2016-2023数据（列最全）
        base_cols = base_df.columns.tolist()
        base_median_dict = st.session_state["base_median_dict"]
        
        merged_data_list = []
        for file in loaded_files:
            df = file["data"].copy()
            period = file["period"]
            
            # 补全缺失列
            missing_cols = [col for col in base_cols if col not in df.columns]
            for col in missing_cols:
                is_word_freq_col = any(keyword in col for keyword in WORD_FREQ_KEYWORDS)
                if is_word_freq_col:
                    df[col] = 0  # 词频列早期填0
                else:
                    df[col] = base_median_dict.get(col, 0)  # 非词频列用基准中位数填
                df[col] = pd.to_numeric(df[col], errors="coerce")
            
            # 处理已有列缺失值
            for col in df.columns:
                if col not in REQUIRED_COLS and df[col].dtype in [np.float64, np.int64]:
                    df[col] = df[col].fillna(df[col].median())
            
            df = df[base_cols]
            merged_data_list.append(df)
        
        # 合并去重
        full_cycle_data = pd.concat(merged_data_list, ignore_index=True)
        full_cycle_data = full_cycle_data.drop_duplicates(subset=["股票代码", "年份"])
        full_cycle_data = full_cycle_data[(full_cycle_data["年份"] >= 1999) & (full_cycle_data["年份"] <= 2023)]
        
        # 识别词频列和传统列
        word_freq_cols = [
            col for col in full_cycle_data.columns 
            if col not in REQUIRED_COLS 
            and any(keyword in col for keyword in WORD_FREQ_KEYWORDS)
            and full_cycle_data[col].dtype in [np.float64, np.int64]
        ]
        traditional_cols = [
            col for col in full_cycle_data.columns 
            if col not in REQUIRED_COLS + word_freq_cols 
            and full_cycle_data[col].dtype in [np.float64, np.int64]
        ]
        
        # 存储结果
        st.session_state["full_cycle_data"] = full_cycle_data
        st.session_state["word_freq_cols"] = word_freq_cols
        st.session_state["traditional_cols"] = traditional_cols
        
        # 展示合并结果
        st.success("🎉 1999-2023全周期数据合并完成！")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("全周期数据总行数", len(full_cycle_data))
        with col2:
            min_year = int(full_cycle_data["年份"].min())
            max_year = int(full_cycle_data["年份"].max())
            st.metric("覆盖年份范围", f"{min_year}-{max_year}")
        with col3:
            st.metric("涉及上市公司数量", full_cycle_data["股票代码"].nunique())
        with col4:
            st.metric("指标总列数（含词频）", len(full_cycle_data.columns))
        
        # 数据预览
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**📄 最新年份数据预览（含词频）**")
            try:
                latest_year_data = full_cycle_data[full_cycle_data["年份"] == max_year].head(3)
                show_word_freq_cols = word_freq_cols[:3] if len(word_freq_cols)>=3 else word_freq_cols
                st.dataframe(latest_year_data[REQUIRED_COLS + show_word_freq_cols], use_container_width=True)
            except Exception as e:
                st.warning(f"⚠️ 预览最新年份数据失败：{str(e)}")
        with col_b:
            st.markdown(f"**📄 最早年份数据预览（传统指标）**")
            try:
                earliest_year_data = full_cycle_data[full_cycle_data["年份"] == min_year].head(3)
                show_traditional_cols = traditional_cols[:3] if len(traditional_cols)>=3 else traditional_cols
                st.dataframe(earliest_year_data[REQUIRED_COLS + show_traditional_cols], use_container_width=True)
            except Exception as e:
                st.warning(f"⚠️ 预览最早年份数据失败：{str(e)}")
else:
    st.info("ℹ️ 需3个时间段指数数据全部加载成功，才能进行全周期合并")

st.markdown("---")


# ===================== 第三步：PCA指数构造（逻辑不变，新增行业数据合并） =====================
st.subheader("3. 🧠 PCA数字化转型指数构造")

# 侧边栏参数配置（逻辑不变）
with st.sidebar:
    st.header("🔧 指数构造参数配置")
    
    if st.session_state["full_cycle_data"] is not None:
        word_freq_cols = st.session_state["word_freq_cols"]
        traditional_cols = st.session_state["traditional_cols"]
        
        # 指标选择
        st.subheader("📋 选择PCA输入指标")
        st.markdown("（至少选择2个指标，建议各选部分）")
        selected_traditional = st.multiselect(
            "1. 传统数字化指标",
            options=traditional_cols,
            default=traditional_cols[:3] if len(traditional_cols)>=3 else traditional_cols,
            help="如研发投入、IT支出、数字化设备投入等"
        )
        selected_word_freq = st.multiselect(
            "2. 词频指标",
            options=word_freq_cols,
            default=word_freq_cols[:2] if len(word_freq_cols)>=2 else word_freq_cols,
            help="如数字化、人工智能、大数据等关键词相关列"
        )
        selected_pca_cols = selected_traditional + selected_word_freq
        
        # PCA算法参数
        st.subheader("⚙️ PCA算法参数")
        n_components = st.slider(
            "主成分数量",
            min_value=1,
            max_value=6,
            value=3,
            help="融合词频后建议选择3-4个，确保方差解释力"
        )
        variance_threshold = st.slider(
            "累计方差解释阈值",
            min_value=0.7,
            max_value=0.95,
            value=0.85,
            step=0.01,
            help="建议≥0.85，确保指数能解释大部分数据变异"
        )
        
        # 开始构造指数按钮
        start_pca = st.button("🚀 开始构造全周期指数", type="primary")
    else:
        st.info("ℹ️ 需先完成全周期数据合并，再配置参数")

# PCA核心分析函数（逻辑不变）
def run_pca_analysis(data, pca_cols, n_components, variance_threshold):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    pca_data = data[pca_cols].copy()
    pca_data_imputed = imputer.fit_transform(pca_data)
    pca_data_scaled = scaler.fit_transform(pca_data_imputed)
    
    pca = PCA(n_components=n_components)
    pca_result = pca.fit_transform(pca_data_scaled)
    
    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    
    pca_summary = pd.DataFrame({
        "主成分": [f"PC{i+1}" for i in range(len(explained_var))],
        "单方差解释比例": [f"{v:.3f}" for v in explained_var],
        "累计方差解释比例": [f"{cv:.3f}" for cv in cumulative_var]
    })
    
    # 构造指数并标准化到0-100
    weights = explained_var / sum(explained_var)
    dt_index = np.dot(pca_result, weights)
    dt_index_norm = (dt_index - dt_index.min()) / (dt_index.max() - dt_index.min()) * 100
    
    return dt_index, dt_index_norm, pca_summary, pca

# 执行PCA分析并生成指数（新增：合并行业数据）
if "start_pca" not in locals():
    start_pca = False

if start_pca and st.session_state["full_cycle_data"] is not None:
    if len(selected_pca_cols) < 2:
        st.error("⚠️ 请至少选择2个指标用于PCA分析！")
    else:
        with st.spinner("🔄 正在执行PCA分析（融合词频+传统指标）..."):
            full_cycle_data = st.session_state["full_cycle_data"]
            
            # 执行PCA
            dt_index, dt_index_norm, pca_summary, pca = run_pca_analysis(
                full_cycle_data, selected_pca_cols, n_components, variance_threshold
            )
            
            # 整理指数结果
            full_cycle_index = full_cycle_data[REQUIRED_COLS].copy()
            full_cycle_index["数字化转型指数（原始）"] = dt_index.round(4)
            full_cycle_index["数字化转型指数（0-100）"] = dt_index_norm.round(2)
            
            # 新增：合并行业数据到指数结果中
            industry_data = st.session_state["industry_data"]
            if industry_data is not None:
                full_cycle_index_with_industry = pd.merge(
                    full_cycle_index,
                    industry_data,
                    on=["股票代码", "年份"],
                    how="left"
                )
                full_cycle_index_with_industry["行业名称"] = full_cycle_index_with_industry["行业名称"].fillna("未知行业")
                st.session_state["full_cycle_index_with_industry"] = full_cycle_index_with_industry
                st.success("✅ 指数数据与行业数据合并完成！")
            else:
                st.session_state["full_cycle_index_with_industry"] = full_cycle_index
                st.warning("⚠️ 行业数据缺失，指数结果不含行业信息")
            
            # 存储结果
            st.session_state["full_cycle_index"] = full_cycle_index
            st.session_state["pca_summary_cycle"] = pca_summary
            
            # 验证方差
            final_cum_var = float(pca_summary["累计方差解释比例"].iloc[-1])
            if final_cum_var >= variance_threshold:
                st.success(f"✅ 全周期指数构造成功！累计方差解释比例：{final_cum_var}（达标）")
            else:
                st.warning(f"⚠️ 指数构造完成！累计方差解释比例：{final_cum_var}（未达阈值{variance_threshold}，建议增加主成分数量）")
            
            # 展示PC1贡献度
            st.markdown("**🔍 核心主成分（PC1）指标贡献度**")
            pc1_loadings = pd.DataFrame({
                "指标名称": selected_pca_cols,
                "PC1贡献系数": pca.components_[0].round(3),
                "贡献绝对值": np.abs(pca.components_[0]).round(3)
            }).sort_values("贡献绝对值", ascending=False)
            st.dataframe(pc1_loadings, use_container_width=True)

# 展示PCA汇总（逻辑不变）
if st.session_state["pca_summary_cycle"] is not None:
    st.markdown("**📊 PCA主成分分析汇总**")
    st.dataframe(st.session_state["pca_summary_cycle"], use_container_width=True)

st.markdown("---")


# ===================== 第四步：结果展示与导出（逻辑不变） =====================
st.subheader("4. 📈 全周期指数结果展示与导出")

full_cycle_index = st.session_state["full_cycle_index"]
if full_cycle_index is not None:
    # 数据筛选
    st.markdown("**🔍 数据筛选**")
    col1, col2 = st.columns(2)
    with col1:
        all_years = sorted(full_cycle_index["年份"].unique())
        selected_years = st.multiselect(
            "选择年份（可多选）",
            options=all_years,
            default=all_years[-5:] if len(all_years)>=5 else all_years
        )
    with col2:
        company_search = st.text_input("企业名称搜索（模糊匹配）", placeholder="例如：贵州茅台、腾讯控股")
    
    # 应用筛选
    filtered_df = full_cycle_index[full_cycle_index["年份"].isin(selected_years)]
    if company_search:
        filtered_df = filtered_df[filtered_df["企业名称"].str.contains(company_search, case=False, na=False)]
    
    # 筛选结果展示
    st.markdown(f"**📋 筛选结果（共{len(filtered_df)}条记录）**")
    display_cols = ["股票代码", "企业名称", "年份", "数字化转型指数（0-100）"]
    st.dataframe(
        filtered_df[display_cols].round(2),
        use_container_width=True,
        height=400
    )
    
    # 年度统计趋势
    st.markdown("**📊 年度指数统计趋势**")
    year_stats = full_cycle_index.groupby("年份")["数字化转型指数（0-100）"].agg([
        "count", "mean", "median", "std", "max", "min"
    ]).round(2)
    year_stats.columns = ["企业数量", "年度均值", "年度中位数", "标准差", "年度最大值", "年度最小值"]
    st.dataframe(year_stats, use_container_width=True)
    
    # 数据导出
    st.markdown("**💾 全量数据导出**")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # 核心指数结果（含行业信息）
        st.session_state["full_cycle_index_with_industry"].to_excel(writer, sheet_name="1999-2023指数+行业", index=False)
        # PCA分析汇总
        st.session_state["pca_summary_cycle"].to_excel(writer, sheet_name="PCA分析汇总", index=False)
        # 年度统计数据
        year_stats.to_excel(writer, sheet_name="年度统计趋势")
        # 原始词频数据
        word_freq_raw = st.session_state["full_cycle_data"][
            st.session_state["full_cycle_data"]["年份"] >= 2016
        ][REQUIRED_COLS + st.session_state["word_freq_cols"]]
        word_freq_raw.to_excel(writer, sheet_name="2016-2023词频原始数据", index=False)
    
    output.seek(0)
    st.download_button(
        label="📥 下载1999-2023全周期完整数据（含行业）",
        data=output,
        file_name="上市公司数字化转型指数_1999-2023全周期（含行业）.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary"
    )
else:
    st.info("ℹ️ 请点击侧边栏「开始构造全周期指数」按钮，生成结果后查看")

st.markdown("---")

# ===================== 第五步：行业对比分析（含折线图） =====================
st.subheader("5. 🏭 行业对比分析（含折线图可视化）")

# 检查是否有带行业的指数数据
full_cycle_index_with_industry = st.session_state["full_cycle_index_with_industry"]
if full_cycle_index_with_industry is None:
    st.info("ℹ️ 请先完成指数构造（点击侧边栏「开始构造全周期指数」），才能进行行业对比分析")
else:
    # 新增：行业对比交互控件（2个标签页）
    tab1, tab2 = st.tabs(["📊 企业 vs 行业 vs 全市场", "🏭 多行业趋势对比"])
    
    # -------------------------- 标签页1：企业 vs 行业 vs 全市场 --------------------------
    with tab1:
        st.markdown("### 企业与行业/全市场指数趋势对比")
        
        # 初始化变量（避免后续报错）
        selected_code = ""
        selected_name = ""
        matched_target_company = None  # 初始化为None，后续赋值为字典
        target_industry = None
        
        # 交互控件：选择企业和年份范围
        col1, col2 = st.columns(2)
        
        # 左侧：企业搜索与选择
        with col1:
            st.markdown("#### 搜索企业 → 匹配同行业竞争企业")
            # 1. 输入参考企业名称
            target_company_input = st.text_input(
                "输入参考企业名称", 
                placeholder="例如：贵州茅台",
                help="输入后将自动匹配该企业所属行业的其他竞争企业"
            )
            
            # 2. 定位参考企业的所属行业
            if target_company_input:
                # 模糊匹配参考企业
                matched_targets = full_cycle_index_with_industry[
                    full_cycle_index_with_industry["企业名称"].str.contains(target_company_input, case=False, na=False)
                ][["股票代码", "企业名称", "行业名称"]].drop_duplicates()
                
                if len(matched_targets) == 0:
                    st.warning(f"⚠️ 未找到“{target_company_input}”相关企业")
                else:
                    # 选择第一个匹配的参考企业，并转换为字典（避免Series导致的布尔判断错误）
                    matched_target_company = matched_targets.iloc[0].to_dict()
                    target_industry = matched_target_company["行业名称"]
                    st.info(f"✅ 已定位参考企业：{matched_target_company['股票代码']}-{matched_target_company['企业名称']}\n所属行业：{target_industry}")
                    
                    # 3. 筛选同行业的其他企业（排除参考企业）
                    competitor_data = full_cycle_index_with_industry[
                        (full_cycle_index_with_industry["行业名称"] == target_industry) &
                        (full_cycle_index_with_industry["股票代码"] != matched_target_company["股票代码"])
                    ][["股票代码", "企业名称"]].drop_duplicates()
                    
                    # 生成竞争企业选项
                    competitor_options = sorted(
                        competitor_data.apply(lambda x: f"{x['股票代码']}-{x['企业名称']}", axis=1)
                    )
                    
                    if len(competitor_options) == 0:
                        st.warning(f"⚠️ {target_industry}行业无其他竞争企业")
                    else:
                        # 4. 下拉选择竞争企业
                        selected_competitor = st.selectbox(
                            "同行业竞争企业（匹配结果）",
                            options=competitor_options,
                            help=f"来自{target_industry}行业的其他企业"
                        )
                        # 解析竞争企业代码和名称
                        selected_code = selected_competitor.split("-")[0]
                        selected_name = selected_competitor.split("-")[1]
            else:
                st.info("请输入参考企业名称，自动匹配同行业竞争企业")
        
        # 数据筛选与绘制（只有选择了竞争企业和参考企业后才执行）
        # 修复：使用字典的None判断，避免Series的布尔判断错误
        if selected_code and matched_target_company is not None:
            # 右侧：年份范围选择（移到条件内，避免空值报错）
            with col2:
                all_years = sorted(full_cycle_index_with_industry["年份"].unique())
                selected_years = st.slider(
                    "选择年份范围",
                    min_value=all_years[0],
                    max_value=all_years[-1],
                    value=(all_years[-10], all_years[-1])
                )
                year_start, year_end = selected_years
            
            # 1. 竞争企业数据
            company_data = full_cycle_index_with_industry[
                (full_cycle_index_with_industry["股票代码"] == selected_code) &
                (full_cycle_index_with_industry["年份"] >= year_start) &
                (full_cycle_index_with_industry["年份"] <= year_end)
            ].sort_values("年份")

            # 2. 参考企业数据（使用字典的股票代码）
            target_company_data = full_cycle_index_with_industry[
                (full_cycle_index_with_industry["股票代码"] == matched_target_company["股票代码"]) &
                (full_cycle_index_with_industry["年份"] >= year_start) &
                (full_cycle_index_with_industry["年份"] <= year_end)
            ].sort_values("年份")

            if company_data.empty or target_company_data.empty:
                st.warning(f"⚠️ 部分企业在{year_start}-{year_end}年无数据")
            else:
                # 3. 行业均值数据
                selected_industry = company_data["行业名称"].iloc[0]
                industry_avg_data = full_cycle_index_with_industry[
                    (full_cycle_index_with_industry["行业名称"] == selected_industry) &
                    (full_cycle_index_with_industry["年份"] >= year_start) &
                    (full_cycle_index_with_industry["年份"] <= year_end)
                ].groupby("年份")["数字化转型指数（0-100）"].mean().reset_index()
                industry_avg_data.columns = ["年份", "行业均值"]
                
                # 4. 全市场均值数据
                market_avg_data = full_cycle_index_with_industry[
                    (full_cycle_index_with_industry["年份"] >= year_start) &
                    (full_cycle_index_with_industry["年份"] <= year_end)
                ].groupby("年份")["数字化转型指数（0-100）"].mean().reset_index()
                market_avg_data.columns = ["年份", "全市场均值"]
                
                # 5. 绘制折线图（参考企业+竞争企业+行业均值+全市场均值）
                fig = go.Figure()
                
                # 轨迹1：参考企业（搜索的企业）
                fig.add_trace(go.Scatter(
                    x=target_company_data["年份"],
                    y=target_company_data["数字化转型指数（0-100）"],
                    name=f"{matched_target_company['企业名称']}指数",
                    mode="lines+markers",
                    line=dict(color="#2ECC71", width=2),
                    marker=dict(size=6, symbol="circle")
                ))
                
                # 轨迹2：竞争企业（选中的企业）
                fig.add_trace(go.Scatter(
                    x=company_data["年份"],
                    y=company_data["数字化转型指数（0-100）"],
                    name=f"{selected_name}指数",
                    mode="lines+markers",
                    line=dict(color="#8E44AD", width=2),
                    marker=dict(size=6, symbol="square")
                ))
                
                # 轨迹3：行业均值
                fig.add_trace(go.Scatter(
                    x=industry_avg_data["年份"],
                    y=industry_avg_data["行业均值"],
                    name=f"{selected_industry}行业均值",
                    mode="lines+markers",
                    line=dict(color="#F39C12", width=2, dash="dash"),
                    marker=dict(size=6, symbol="diamond")
                ))
                
                # 轨迹4：全市场均值
                fig.add_trace(go.Scatter(
                    x=market_avg_data["年份"],
                    y=market_avg_data["全市场均值"],
                    name="全市场均值",
                    mode="lines+markers",
                    line=dict(color="#3498DB", width=2, dash="dot"),
                    marker=dict(size=6, symbol="cross")
                ))
                
                # 图表样式配置
                fig.update_layout(
                    title=f"{matched_target_company['企业名称']}与{selected_name}数字化转型指数对比（{year_start}-{year_end}）",
                    xaxis_title="年份",
                    yaxis_title="数字化转型指数",
                    legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="right", x=0.99),
                    height=500,
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # 6. 展示核心对比指标
                st.markdown("### 📋 核心对比指标（最新年份）")
                latest_year = year_end
                
                # 企业最新指数
                company_latest_index = company_data[company_data["年份"] == latest_year]["数字化转型指数（0-100）"].iloc[0]
                target_latest_index = target_company_data[target_company_data["年份"] == latest_year]["数字化转型指数（0-100）"].iloc[0]
                
                # 行业均值
                industry_latest_data = industry_avg_data[industry_avg_data["年份"] == latest_year]
                industry_latest_avg = industry_latest_data["行业均值"].iloc[0] if not industry_latest_data.empty else 0.0
                
                # 全市场均值
                market_latest_data = market_avg_data[market_avg_data["年份"] == latest_year]
                market_latest_avg = market_latest_data["全市场均值"].iloc[0] if not market_latest_data.empty else 0.0
                
                # 对比指标展示
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric(f"{matched_target_company['企业名称']}（{latest_year}年）", f"{target_latest_index:.2f}")
                with col2:
                    st.metric(f"{selected_name}（{latest_year}年）", f"{company_latest_index:.2f}")
                with col3:
                    diff_industry = company_latest_index - industry_latest_avg
                    st.metric(f"与行业均值差值", f"{diff_industry:.2f}", 
                            delta="高于行业" if diff_industry > 0 else "低于行业")
                with col4:
                    diff_market = company_latest_index - market_latest_avg
                    st.metric(f"与全市场均值差值", f"{diff_market:.2f}",
                            delta="高于市场" if diff_market > 0 else "低于市场")
    
    # -------------------------- 标签页2：多行业趋势对比 --------------------------
    with tab2:
        st.markdown("### 多行业指数均值趋势对比")
        
        # 交互控件：选择多个行业和年份范围
        col1, col2 = st.columns(2)
        with col1:
            # 行业选择（支持多选）
            industry_options = sorted(full_cycle_index_with_industry["行业名称"].unique())
            selected_industries = st.multiselect(
                "选择要对比的行业（可多选）",
                options=industry_options,
                default=["货币金融服务", "软件和信息技术服务业", "房地产业"],
                help="选择多个行业进行趋势对比"
            )
        
        with col2:
            # 年份范围选择
            all_years = sorted(full_cycle_index_with_industry["年份"].unique())
            selected_years_multi = st.slider(
                "选择年份范围",
                min_value=all_years[0],
                max_value=all_years[-1],
                value=(all_years[-15], all_years[-1])
            )
            year_start_multi, year_end_multi = selected_years_multi
        
        # 数据筛选与计算
        if not selected_industries:
            st.warning("⚠️ 请至少选择1个行业进行对比")
        else:
            # 计算每个选中行业的历年均值
            industry_trend_data = []
            for industry in selected_industries:
                industry_data = full_cycle_index_with_industry[
                    (full_cycle_index_with_industry["行业名称"] == industry) &
                    (full_cycle_index_with_industry["年份"] >= year_start_multi) &
                    (full_cycle_index_with_industry["年份"] <= year_end_multi)
                ].groupby("年份")["数字化转型指数（0-100）"].agg([
                    "mean", "count"
                ]).reset_index()
                industry_data["行业名称"] = industry
                industry_data.columns = ["年份", "行业均值", "企业数量", "行业名称"]
                industry_trend_data.append(industry_data)
            
            # 合并数据
            combined_trend_data = pd.concat(industry_trend_data, ignore_index=True)
            
            # 绘制多行业折线图
            fig_multi = go.Figure()
            # 为每个行业添加一条线
            colors = ["#2ECC71", "#FF6B6B", "#3498DB", "#9B59B6", "#F39C12", "#1ABC9C"]
            for i, industry in enumerate(selected_industries):
                industry_data = combined_trend_data[combined_trend_data["行业名称"] == industry]
                if not industry_data.empty:
                    fig_multi.add_trace(go.Scatter(
                        x=industry_data["年份"],
                        y=industry_data["行业均值"],
                        name=industry,
                        mode="lines+markers",
                        line=dict(color=colors[i % len(colors)], width=2),
                        marker=dict(size=6),
                        hovertext=[f"企业数量：{int(cnt)}" for cnt in industry_data["企业数量"]],
                        hoverinfo="x+y+text"
                    ))
            
            # 图表样式配置
            fig_multi.update_layout(
                title=f"多行业数字化转型指数均值趋势（{year_start_multi}-{year_end_multi}）",
                xaxis_title="年份",
                yaxis_title="数字化转型指数（0-100）",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=500,
                template="streamlit"
            )
            st.plotly_chart(fig_multi, use_container_width=True)
            
            # 展示各行业最新年份统计
            st.markdown(f"### 📋 各行业最新年份统计（{year_end_multi}年）")
            latest_industry_stats = combined_trend_data[combined_trend_data["年份"] == year_end_multi][
                ["行业名称", "行业均值", "企业数量"]
            ].sort_values("行业均值", ascending=False)
            if latest_industry_stats.empty:
                st.warning(f"⚠️ 所选行业在{year_end_multi}年无数据")
            else:
                st.dataframe(
                    latest_industry_stats.round(2),
                    use_container_width=True,
                    column_config={
                        "行业均值": st.column_config.NumberColumn("行业指数均值（0-100）"),
                        "企业数量": st.column_config.NumberColumn("样本企业数量")
                    }
                )

st.markdown("---")


# ===================== 底部使用说明（新增行业功能说明） =====================
st.markdown("### 📖 使用说明")
st.markdown("1. **文件准备**：确保以下文件在指定目录：")
st.markdown("- 3个指数文件（99-07年汇总.xlsx、2008-2015年份数据.xlsx、数字化转型词频统计_2016-2023.xlsx）")
st.markdown("- 1个行业文件（上市公司年度行业代码至2021.xlsx）")
st.markdown("2. **环境搭建**：安装依赖库（已安装可跳过）：")
st.code('"E:/π森/python.exe" -m pip install streamlit pandas numpy scikit-learn openpyxl xlrd plotly -i https://mirrors.aliyun.com/pypi/simple/', language='bash')
st.markdown("3. **运行APP**：命令行执行（禁用文件监视，避免报错）：")
st.code('"E:/π森/python.exe" -m streamlit run "e:/1999-2007/Excel词频汇总99-23/import streamlit.py" --server.fileWatcherType none', language='bash')
st.markdown("4. **指数构造**：侧边栏选择PCA指标（传统+词频各选至少1个），点击「开始构造全周期指数」")
st.markdown("5. **行业对比**：")
st.markdown("   - 「企业 vs 行业 vs 全市场」：选择企业，查看其与所属行业、全市场的历年趋势对比")
st.markdown("   - 「多行业趋势对比」：选择多个行业，查看行业间历年指数均值趋势")
st.markdown("6. **数据导出**：下载含行业信息的全周期数据，用于后续分析")

