"""
Streamlit app — StockMarket Suggestion Bot (v2)
Beautiful modern UI (Streamlit) — offline/manual input version.
Features:
- Manual input of results (Add Up/Down buttons or paste sequence)
- Markov + Logistic Regression suggestions
- Rolling probabilities and frequency charts (plotly)
- Session persistence and CSV export
- Simulation (Monte Carlo) of N next steps from Markov chain
- Lightweight, self-contained single-file app

How to run:
1. python -m venv .venv
2. .venv\Scripts\activate (Windows) or source .venv/bin/activate (mac/linux)
3. pip install -r requirements.txt
4. streamlit run streamlit_stockmarket_v2.py

Recommended requirements.txt:
streamlit
pandas
numpy
scikit-learn
plotly

Notes:
- This app is educational. Use responsibly.
"""

import streamlit as st
import pandas as pd
import numpy as np
from collections import defaultdict, deque
from io import StringIO
import base64

# Optional imports
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    SKLEARN = True
except Exception:
    SKLEARN = False

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY = True
except Exception:
    PLOTLY = False

# --- Page config & styles ---
st.set_page_config(page_title="StockMarket Suggestion — Bot (v2)", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #0f172a 0%, #021024 100%); color: #e6eef8; }
    .box { background: rgba(255,255,255,0.03); padding: 16px; border-radius: 12px; }
    .muted { color: #9fb3d6; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Utilities ---
def seq_to_df(seq):
    df = pd.DataFrame({'result': ['Up' if x==1 else 'Down' for x in seq]})
    df['numeric'] = df['result'].map({'Down':0,'Up':1})
    df['index'] = range(1, len(df)+1)
    return df

def markov_predict(seq, order=1):
    # Build transition probabilities for given order
    if len(seq) < 1:
        return 0.5
    counts = defaultdict(lambda: defaultdict(int))
    for i in range(len(seq)-order):
        key = tuple(seq[i:i+order])
        nxt = seq[i+order]
        counts[key][nxt] += 1
    last_key = tuple(seq[-order:]) if len(seq) >= order else tuple(seq)
    nxt_counts = counts.get(last_key, {})
    if not nxt_counts:
        # fallback overall frequency
        return sum(seq)/len(seq)
    total = sum(nxt_counts.values())
    return nxt_counts.get(1,0)/total

def build_dataset(seq, window=4):
    X=[]; y=[]
    for i in range(len(seq)-window):
        X.append(seq[i:i+window])
        y.append(seq[i+window])
    if X:
        return np.array(X), np.array(y)
    return np.empty((0,window)), np.array([])

def logistic_predict(seq, window=4):
    if not SKLEARN:
        return None, 'scikit-learn not installed'
    X,y = build_dataset(seq, window)
    if len(X) < 5:
        return None, 'Não há dados suficientes (min 5 exemplos)'
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LogisticRegression(solver='liblinear')
    model.fit(Xs, y)
    last = np.array(seq[-window:]) if len(seq) >= window else np.array(([0]*(window-len(seq)))+seq)
    prob = model.predict_proba(scaler.transform(last.reshape(1,-1)))[0][1]
    return prob, model

def simulate_markov(seq, steps=10, order=1):
    prob = markov_predict(seq, order)
    out = []
    current = deque(seq[-order:], maxlen=order)
    for _ in range(steps):
        p = markov_predict(list(current), order)
        nxt = 1 if np.random.rand() < p else 0
        out.append(nxt)
        current.append(nxt)
    return out

# CSV helper
def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8')

def download_link_csv(df, filename='history.csv'):
    b = df_to_csv_bytes(df)
    b64 = base64.b64encode(b).decode()
    href = f"data:file/csv;base64,{b64}"
    return href

# --- Session State ---
if 'seq' not in st.session_state:
    st.session_state.seq = []  # list of 1/0
if 'notes' not in st.session_state:
    st.session_state.notes = []

# --- Layout ---
left, right = st.columns([3,2])
with left:
    st.markdown("# 🤖 StockMarket Suggestion — Offline Bot")
    st.markdown("<div class='muted'>Insira resultados manualmente ou cole uma sequência. O sistema aprende incrementalmente e mostra sugestões com confiança.</div>", unsafe_allow_html=True)
    st.markdown("---")

    with st.container():
        st.markdown('<div class="box">', unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1,1,2])
        with col1:
            if st.button('➕ Adicionar Up'):
                st.session_state.seq.append(1)
        with col2:
            if st.button('➖ Adicionar Down'):
                st.session_state.seq.append(0)
        with col3:
            pasted = st.text_input('Colar sequência (ex: Up,Down,Up)', '')
            if st.button('Importar sequência') and pasted.strip():
                tokens = [t.strip().lower() for t in pasted.replace(';',',').split(',') if t.strip()]
                for t in tokens:
                    if t.startswith('u'):
                        st.session_state.seq.append(1)
                    elif t.startswith('d'):
                        st.session_state.seq.append(0)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('---')
    st.subheader('Controlo rápido')
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button('Limpar histórico'):
            st.session_state.seq = []
    with c2:
        if st.button('Remover último'):
            if st.session_state.seq:
                st.session_state.seq.pop()
    with c3:
        note = st.text_input('Nota curta (opcional)')
        if st.button('Guardar nota') and note.strip():
            st.session_state.notes.append(note.strip())

    st.markdown('---')
    st.subheader('Sugestões & Modelos')
    model_choice = st.selectbox('Modelo', options=['Markov (rápido)','Logistic (melhor com dados)'])
    window = st.slider('Janela (para Logistic)', min_value=2, max_value=12, value=4)
    sim_steps = st.number_input('Simular N passos (Markov)', min_value=3, max_value=200, value=20)

    if st.button('Calcular sugestão'):
        seq = st.session_state.seq
        if not seq:
            st.warning('Sem dados — adiciona alguns resultados manualmente.')
        else:
            if model_choice.startswith('Markov'):
                p_up = markov_predict(seq, order=1)
                st.metric('Sugestão (Markov)', 'Up' if p_up>=0.5 else 'Down', f'P(Up)={p_up:.2%}')
            else:
                res = logistic_predict(seq, window=window)
                if res[0] is None:
                    st.error(res[1])
                else:
                    prob, _ = res
                    st.metric('Sugestão (Logistic)', 'Up' if prob>=0.5 else 'Down', f'P(Up)={prob:.2%}')

            # Simulation preview
            sim = simulate_markov(seq, steps=sim_steps, order=1)
            up_count = sum(sim)
            st.info(f'Simulação Markov ({sim_steps} passos): Up {up_count} / {sim_steps} ({up_count/sim_steps:.2%})')

with right:
    st.markdown('## Estado atual')
    seq = st.session_state.seq
    df = seq_to_df(seq) if seq else pd.DataFrame(columns=['result','numeric','index'])
    st.write('Total:', len(seq))
    if not seq:
        st.info('Ainda sem resultados. Usa os botões à esquerda para adicionar.')
    else:
        # charts
        if PLOTLY:
            freq = df['result'].value_counts().reindex(['Up','Down']).fillna(0)
            fig = go.Figure(data=[go.Bar(x=freq.index, y=freq.values)])
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

            # rolling probability
            df['rolling_up'] = df['numeric'].rolling(5, min_periods=1).mean()
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=df['index'], y=df['rolling_up'], mode='lines+markers', name='P(Up) rolling(5)'))
            fig2.update_layout(template='plotly_dark', xaxis_title='Round', yaxis_title='Probabilidade Up')
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.write(df['result'].value_counts())
            st.line_chart(df['numeric'].rolling(5, min_periods=1).mean())

    st.markdown('---')
    st.subheader('Exportar / Histórico')
    if not df.empty:
        csv_href = download_link_csv(df, 'history.csv')
        st.markdown(f"[Download CSV]({csv_href})")
    st.write('Notas guardadas:')
    for n in st.session_state.notes[::-1]:
        st.write('- ', n)

st.markdown('---')
st.caption('Nota: App educativo. Resultados passados não garantem resultados futuros. Joga com responsabilidade.')

# EOF
