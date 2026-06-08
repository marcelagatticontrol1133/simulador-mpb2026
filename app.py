"""
Simulador Integrador de Bioprocesos - MPB 2026
Dra. Marcela Gatti - Maestria en Procesos Biotecnologicos

Caso base: Saccharomyces cerevisiae -> Etanol
  Modelos: Monod + Luedeking-Piret
  Unidades: Batch -> CSTR-EE -> Dinamica -> Control PID

Para correr localmente:
    pip install streamlit numpy scipy matplotlib
    streamlit run app.py

Para deploy gratuito:
    https://streamlit.io/cloud
"""

import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve as lin_solve
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ------------------------------------------------------------------
# CONFIGURACION
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Simulador Bioprocesos MPB 2026",
    page_icon="x",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-title  { font-size:2rem; font-weight:700; color:#1a5276; }
.unit-header { font-size:1.3rem; font-weight:600; color:#1a5276;
               border-left:4px solid #2e86c1; padding-left:10px; margin-top:1rem; }
.param-box   { background:#eaf4fb; border-radius:8px; padding:12px;
               border:1px solid #aed6f1; margin-bottom:1rem; }
.result-box  { background:#eafaf1; border-radius:8px; padding:12px;
               border:1px solid #a9dfbf; margin-bottom:1rem; }
.warn-box    { background:#fef9e7; border-radius:8px; padding:12px;
               border:1px solid #f9e79f; margin-bottom:1rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# SIDEBAR - PARAMETROS GLOBALES
# ------------------------------------------------------------------
st.sidebar.markdown("## Parametros del sistema")
st.sidebar.markdown("*S. cerevisiae -> Etanol*")
st.sidebar.markdown("---")
st.sidebar.markdown("**Cinetica de Monod**")
mu_max = st.sidebar.slider("mu_max  (1/h)",     0.10, 0.80, 0.40, 0.01)
Ks     = st.sidebar.slider("Ks  (g/L)",         0.01, 1.00, 0.15, 0.01)
st.sidebar.markdown("**Rendimientos**")
Y_XS   = st.sidebar.slider("Y_XS  (gX/gS)",     0.05, 0.30, 0.10, 0.01)
Y_PS   = st.sidebar.slider("Y_PS  (gP/gS)",     0.20, 0.51, 0.46, 0.01)
st.sidebar.markdown("**Luedeking-Piret**")
alpha  = st.sidebar.slider("alpha  (gP/gX)",    0.10, 1.00, 0.46, 0.01)
beta   = st.sidebar.slider("beta  (gP/gX/h)",   0.00, 0.10, 0.02, 0.005)
st.sidebar.markdown("**Alimentacion**")
S0     = st.sidebar.slider("S0  (g/L)",          10.0, 200.0, 100.0, 5.0)
V      = st.sidebar.slider("Volumen  (L)",        100,  2000,  500,   50)
st.sidebar.markdown("---")
st.sidebar.caption("MPB 2026 - Dra. Marcela Gatti")

# ------------------------------------------------------------------
# NAVEGACION
# ------------------------------------------------------------------
st.markdown('<div class="main-title">Simulador Integrador de Bioprocesos - MPB 2026</div>',
            unsafe_allow_html=True)
st.markdown("**Caso base:** *Saccharomyces cerevisiae* -> Etanol. Mismo sistema, complejidad creciente en cada unidad.")
st.markdown("---")

unidad = st.radio(
    "Selecciona la unidad:",
    ["U1 - Modelado Batch",
     "U2 - Estado Estacionario (CSTR)",
     "U3 - Dinamica (perturbaciones)",
     "U4 - Control PID"],
    horizontal=True,
)
st.markdown("---")


# ==================================================================
# UNIDAD 1 - BATCH
# ==================================================================
if unidad == "U1 - Modelado Batch":
    st.markdown('<div class="unit-header">Unidad 1 - Modelado del Fermentador Batch</div>',
                unsafe_allow_html=True)
    st.markdown("""
    Tres EDOs acopladas (Monod + Luedeking-Piret):

    $$\\frac{dX}{dt} = \\mu X, \\quad \\mu = \\frac{\\mu_{max} S}{K_s + S}$$

    $$\\frac{dS}{dt} = -\\frac{\\mu X}{Y_{XS}}, \\quad \\frac{dP}{dt} = (\\alpha \\mu + \\beta) X$$
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="param-box">', unsafe_allow_html=True)
        st.markdown("**Condiciones iniciales**")
        X0_b  = st.number_input("X0  (g/L)", 0.01, 5.0,   0.5,  0.1)
        S0_b  = st.number_input("S0_batch  (g/L)", 1.0, 200.0, float(S0), 5.0)
        P0_b  = st.number_input("P0  (g/L)", 0.0,  5.0,   0.0,  0.1)
        t_fin = st.slider("Tiempo de simulacion  (h)", 5, 100, 40)
        st.markdown('</div>', unsafe_allow_html=True)

    def batch_odes(t, y):
        X, S, P = y
        S = max(S, 0.0)
        mu = mu_max * S / (Ks + S)
        return [mu * X, -mu * X / Y_XS, (alpha * mu + beta) * X]

    sol = solve_ivp(batch_odes, [0, t_fin], [X0_b, S0_b, P0_b],
                    max_step=0.1, dense_output=True)
    t_arr = np.linspace(0, t_fin, 500)
    X_arr, S_arr, P_arr = sol.sol(t_arr)

    with col2:
        fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
        fig.suptitle("Fermentacion Batch - S. cerevisiae -> Etanol", fontsize=11)
        for ax, arr, lbl, c in zip(axes,
                                    [X_arr, S_arr, P_arr],
                                    ["X (g/L)", "S (g/L)", "P (g/L)"],
                                    ["blue", "green", "red"]):
            ax.plot(t_arr, arr, color=c, lw=2)
            ax.fill_between(t_arr, arr, alpha=0.12, color=c)
            ax.set_ylabel(lbl)
            ax.grid(True, alpha=0.3)
        axes[2].set_xlabel("Tiempo (h)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    Xf = X_arr[-1]; Sf = S_arr[-1]; Pf = P_arr[-1]
    Y_obs = (Pf - P0_b) / max(S0_b - Sf, 1e-6)
    st.markdown('<div class="result-box">', unsafe_allow_html=True)
    st.markdown("**Resultados al final del batch (t = " + str(t_fin) + " h):**")
    st.markdown(
        "| Variable | Valor |\n|----------|-------|\n"
        "| X final | " + f"{Xf:.2f} g/L |\n"
        "| S residual | " + f"{Sf:.2f} g/L |\n"
        "| P (etanol) | " + f"{Pf:.2f} g/L |\n"
        "| Y_PS observado | " + f"{Y_obs:.3f} gP/gS |\n"
        "| Productividad P/t | " + f"{Pf/t_fin:.3f} g/(L*h) |"
    )
    st.markdown('</div>', unsafe_allow_html=True)


# ==================================================================
# UNIDAD 2 - ESTADO ESTACIONARIO
# ==================================================================
elif unidad == "U2 - Estado Estacionario (CSTR)":
    st.markdown('<div class="unit-header">Unidad 2 - CSTR en Estado Estacionario + Downstream</div>',
                unsafe_allow_html=True)

    tabs = st.tabs(["Biorreactor", "Separador Ax=b", "Extraccion Kremser", "Balance global"])

    # ---- TAB 1: BIORREACTOR ----
    with tabs[0]:
        st.markdown("""
        **CSTR en EE** (Doran Cap. 9):

        $$D_{opt} = \\mu_{max}\\left(1 - \\sqrt{\\frac{K_s}{K_s+S_0}}\\right), \\quad
          S^* = \\frac{K_s D}{\\mu_{max}-D}, \\quad X^* = Y_{XS}(S_0-S^*)$$
        """)
        D_opt     = mu_max * (1 - np.sqrt(Ks / (Ks + S0)))
        D_washout = mu_max * S0 / (Ks + S0)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown('<div class="param-box">', unsafe_allow_html=True)
            D_sel = st.slider("Tasa de dilucion D  (1/h)", 0.01,
                              float(D_washout * 0.98), float(D_opt), 0.001, format="%.3f")
            st.markdown('</div>', unsafe_allow_html=True)

            S_ee = Ks * D_sel / (mu_max - D_sel)
            X_ee = Y_XS * (S0 - S_ee)
            P_ee = Y_PS * (S0 - S_ee)
            Pvol = D_sel * X_ee
            F_out = D_sel * V

            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.markdown("**D_opt = " + f"{D_opt:.4f} 1/h** | D_washout = {D_washout:.4f} 1/h")
            st.markdown(
                "| Variable | Valor |\n|----------|-------|\n"
                "| S* | " + f"{S_ee:.2f} g/L |\n"
                "| X* | " + f"{X_ee:.2f} g/L |\n"
                "| P* (etanol) | " + f"{P_ee:.2f} g/L |\n"
                "| **Pvol** | **" + f"{Pvol:.3f} g/(L*h)** |\n"
                "| F_out | " + f"{F_out:.1f} L/h |"
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            D_vec  = np.linspace(0.001, D_washout * 0.999, 300)
            S_v    = Ks * D_vec / (mu_max - D_vec)
            Pv_vec = D_vec * Y_XS * (S0 - S_v)
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(D_vec, Pv_vec, 'b-', lw=2, label="Pvol(D)")
            ax.axvline(D_opt, color='r', ls='--', lw=1.5, label=f"D_opt={D_opt:.3f}")
            ax.axvline(D_sel, color='orange', ls=':', lw=1.5, label=f"D_sel={D_sel:.3f}")
            ax.plot(D_opt, D_opt * Y_XS * (S0 - Ks*D_opt/(mu_max-D_opt)), 'ro', ms=8)
            ax.set_xlabel("D  (1/h)"); ax.set_ylabel("Pvol  [g/(L*h)]")
            ax.set_title("Productividad volumetrica vs Tasa de dilucion")
            ax.legend(); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

    # ---- TAB 2: SEPARADOR Ax=b ----
    with tabs[1]:
        st.markdown("""
        **Balance del separador como sistema lineal Ax = b**

        Incoagnitas: x = [Cel_S, Eta_S, Agu_S, Agu_T]

        - Ec1: Cel_S = (1 - f_c) * feed_cel
        - Ec2: Eta_S = f_e * feed_eta
        - Ec3: Agu_S + Agu_T = feed_agu
        - Ec4: Agu_S = f_w * feed_agu
        """)
        D_opt2 = mu_max * (1 - np.sqrt(Ks / (Ks + S0)))
        S_ee2  = Ks * D_opt2 / (mu_max - D_opt2)
        X_ee2  = Y_XS * (S0 - S_ee2)
        P_ee2  = Y_PS * (S0 - S_ee2)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown('<div class="param-box">', unsafe_allow_html=True)
            f_c = st.slider("f_c  celulas -> torta",        0.50, 0.99, 0.95, 0.01)
            f_e = st.slider("f_e  etanol -> sobrenadante",  0.50, 0.99, 0.98, 0.01)
            f_w = st.slider("f_w  agua -> sobrenadante",    0.50, 0.99, 0.90, 0.01)
            st.markdown('</div>', unsafe_allow_html=True)

        feed_cel = X_ee2
        feed_eta = P_ee2
        feed_agu = 1000 - X_ee2 - P_ee2
        feed_tot = feed_cel + feed_eta + feed_agu

        A_sep = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 0],
        ])
        b_sep = np.array([(1-f_c)*feed_cel, f_e*feed_eta, feed_agu, f_w*feed_agu])
        x4    = lin_solve(A_sep, b_sep)
        Cel_S, Eta_S, Agu_S, Agu_T = x4
        Cel_T = feed_cel - Cel_S
        Eta_T = feed_eta - Eta_S
        cierre = Cel_S + Eta_S + Agu_S + Cel_T + Eta_T + Agu_T

        with col2:
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.markdown("**Feed (base 1 L):** cel=" + f"{feed_cel:.2f}"
                        + " g/L | eta=" + f"{feed_eta:.2f}"
                        + " g/L | agua=" + f"{feed_agu:.1f} g/L")
            st.markdown(
                "| Corriente | Valor |\n|-----------|-------|\n"
                "| Cel_S (sobrend.) | " + f"{Cel_S:.3f} g/L |\n"
                "| Eta_S (sobrend.) | " + f"{Eta_S:.3f} g/L |\n"
                "| Agu_S (sobrend.) | " + f"{Agu_S:.1f} g/L |\n"
                "| Cel_T (torta)    | " + f"{Cel_T:.3f} g/L |\n"
                "| Eta_T (torta)    | " + f"{Eta_T:.3f} g/L |\n"
                "| Agu_T (torta)    | " + f"{Agu_T:.1f} g/L |\n"
                "| **Cierre masa**  | **" + f"{cierre:.2f} g/L** (feed={feed_tot:.2f}) |"
            )
            st.markdown('</div>', unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(6, 3.5))
            comp    = ["Celulas", "Etanol", "Agua"]
            sobrend = [Cel_S, Eta_S, Agu_S]
            torta   = [Cel_T, Eta_T, Agu_T]
            colors  = ['#2980b9', '#e74c3c', '#27ae60']
            from matplotlib.patches import Patch
            for i, c in enumerate(colors):
                ax.bar(0, sobrend[i], bottom=sum(sobrend[:i]), color=c)
                ax.bar(1, torta[i],   bottom=sum(torta[:i]),   color=c, alpha=0.6)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Sobrenadante", "Torta"])
            ax.set_ylabel("g/L"); ax.set_title("Distribucion en el separador")
            ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, comp)])
            ax.grid(True, axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

    # ---- TAB 3: KREMSER ----
    with tabs[2]:
        st.markdown("""
        **Extraccion L-L - Kremser** (Doran Cap. 13):

        $$E = m \\cdot \\frac{F_S}{F_A}, \\quad
          N = \\frac{\\ln\\left[(1-1/E)\\frac{x_0}{x_N}+1/E\\right]}{\\ln E}$$
        """)
        D_opt3 = mu_max * (1 - np.sqrt(Ks / (Ks + S0)))
        S_ee3  = Ks * D_opt3 / (mu_max - D_opt3)
        P_ee3  = Y_PS * (S0 - S_ee3)
        x0_ext = P_ee3 / 1000

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown('<div class="param-box">', unsafe_allow_html=True)
            m_dist = st.slider("m - coef. distribucion",    1.0, 5.0,  2.5,  0.1)
            FsFA   = st.slider("Fs/FA - razon de caudales", 0.1, 2.0,  0.5,  0.05)
            xN_sp  = st.slider("xN_spec (g/mL)", 0.001, 0.010, 0.002, 0.001, format="%.3f")
            st.markdown('</div>', unsafe_allow_html=True)

            E = m_dist * FsFA
            if E <= 1.0:
                st.markdown('<div class="warn-box">E <= 1: imposible alcanzar la especificacion. Aumenta m o Fs/FA.</div>',
                            unsafe_allow_html=True)
            else:
                N_et = np.log((1 - 1/E) * (x0_ext / xN_sp) + 1/E) / np.log(E)
                Rec  = (x0_ext - xN_sp) / x0_ext * 100
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.markdown(
                    "| Variable | Valor |\n|----------|-------|\n"
                    "| x0 (entrada) | " + f"{x0_ext:.4f} g/mL |\n"
                    "| E | " + f"{E:.2f} |\n"
                    "| N etapas teoricas | " + f"{N_et:.2f} |\n"
                    "| N etapas reales | " + f"{int(np.ceil(N_et))} |\n"
                    "| Recuperacion | " + f"{Rec:.1f} % |"
                )
                st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            if E > 1.0:
                E_vec = np.linspace(1.05, 5.0, 200)
                N_vec = np.log((1 - 1/E_vec) * (x0_ext / xN_sp) + 1/E_vec) / np.log(E_vec)
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot(E_vec, N_vec, 'g-', lw=2)
                ax.axvline(E, color='r', ls='--', lw=1.5, label=f"E actual={E:.2f}")
                ax.plot(E, N_et, 'ro', ms=8)
                ax.set_xlabel("Factor de extraccion E"); ax.set_ylabel("N etapas teoricas")
                ax.set_title("Kremser: etapas necesarias vs factor E")
                ax.set_ylim(0, min(N_vec.max(), 20))
                ax.legend(); ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig); plt.close()

    # ---- TAB 4: BALANCE GLOBAL ----
    with tabs[3]:
        D_opt4 = mu_max * (1 - np.sqrt(Ks / (Ks + S0)))
        S_ee4  = Ks * D_opt4 / (mu_max - D_opt4)
        X_ee4  = Y_XS * (S0 - S_ee4)
        P_ee4  = Y_PS * (S0 - S_ee4)
        F_out4 = D_opt4 * V
        x0_4   = P_ee4 / 1000
        E4     = 2.5 * 0.5
        xN_4   = 0.002
        Rec4   = (x0_4 - xN_4) / x0_4 * 100 if E4 > 1 else 0.0
        m_Sin  = F_out4 * S0 / 1000
        m_Pout = F_out4 * P_ee4 / 1000 * Rec4 / 100
        eta_g  = m_Pout / m_Sin * 100

        st.markdown("**Resumen del proceso completo en estado estacionario:**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("D_opt (1/h)",         f"{D_opt4:.4f}")
        c2.metric("P* etanol (g/L)",      f"{P_ee4:.2f}")
        c3.metric("m_P recuperado (kg/h)",f"{m_Pout:.2f}")
        c4.metric("eta global (%)",        f"{eta_g:.1f}")

        conv_S = (1 - S_ee4/S0)*100
        st.markdown("---")
        st.markdown(
            "| Etapa | Entrada | Salida clave | Eficiencia |\n"
            "|-------|---------|--------------|------------|\n"
            "| CSTR | S0=" + f"{int(S0)} g/L | P*={P_ee4:.1f} g/L, F_out={F_out4:.0f} L/h | Conv. S: {conv_S:.1f}% |\n"
            "| Centrifuga | F_out | Clarificado -> extraccion | — |\n"
            "| Extraccion L-L | x0=" + f"{x0_4:.4f} g/mL | Rec: {Rec4:.1f}% | — |\n"
            "| **Balance global** | " + f"{m_Sin:.1f} kg_S/h | {m_Pout:.2f} kg_P/h | **{eta_g:.1f}%** |"
        )


# ==================================================================
# UNIDAD 3 - DINAMICA
# ==================================================================
elif unidad == "U3 - Dinamica (perturbaciones)":
    st.markdown('<div class="unit-header">Unidad 3 - Respuesta Dinamica del CSTR</div>',
                unsafe_allow_html=True)
    st.markdown("""
    El CSTR no esta siempre en estado estacionario. Ante una perturbacion en D o S0:

    $$\\frac{dX}{dt} = (\\mu - D)X, \\quad
      \\frac{dS}{dt} = D(S_0 - S) - \\frac{\\mu X}{Y_{XS}}, \\quad
      \\frac{dP}{dt} = (\\alpha\\mu + \\beta)X - DP$$
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="param-box">', unsafe_allow_html=True)
        D_opt_d   = mu_max * (1 - np.sqrt(Ks / (Ks + S0)))
        D_wash_d  = mu_max * S0 / (Ks + S0)
        D_ini     = st.slider("D inicial (1/h)", 0.01, float(D_wash_d*0.98),
                              float(D_opt_d), 0.001, format="%.3f")
        tipo      = st.selectbox("Tipo de perturbacion",
                                 ["Escalon en D", "Escalon en S0", "Pulso en D"])
        t_pert    = st.slider("Tiempo de perturbacion (h)", 1, 50, 10)
        t_tot     = st.slider("Tiempo total (h)", 20, 200, 80)

        if tipo == "Escalon en D":
            D_new  = st.slider("D nuevo (1/h)", 0.01, float(D_wash_d*0.98),
                               float(min(D_ini*1.2, D_wash_d*0.95)), 0.001, format="%.3f")
            S0_new = S0
        elif tipo == "Escalon en S0":
            S0_new = st.slider("S0 nuevo (g/L)", 10.0, 200.0, float(S0*0.7), 5.0)
            D_new  = D_ini
        else:
            D_new     = st.slider("D durante el pulso (1/h)", 0.01, float(D_wash_d*0.98),
                                  float(min(D_ini*1.5, D_wash_d*0.95)), 0.001, format="%.3f")
            dur_pulso = st.slider("Duracion del pulso (h)", 1, 20, 5)
            S0_new    = S0
        st.markdown('</div>', unsafe_allow_html=True)

    S_ini = Ks * D_ini / (mu_max - D_ini)
    X_ini = Y_XS * (S0 - S_ini)
    P_ini = Y_PS * (S0 - S_ini)

    def cstr_ode(t, y, D_t, S0_t):
        X, S, P = y
        S = max(S, 0); X = max(X, 0)
        mu = mu_max * S / (Ks + S)
        return [(mu - D_t)*X, D_t*(S0_t - S) - mu*X/Y_XS, (alpha*mu + beta)*X - D_t*P]

    t1_arr = np.linspace(0, t_pert, 200)
    sol1   = solve_ivp(lambda t, y: cstr_ode(t, y, D_ini, S0),
                       [0, t_pert], [X_ini, S_ini, P_ini], max_step=0.1, dense_output=True)
    y_p    = sol1.sol(t_pert)

    if tipo == "Escalon en D":
        sol2 = solve_ivp(lambda t, y: cstr_ode(t, y, D_new, S0),
                         [t_pert, t_tot], y_p, max_step=0.1, dense_output=True)
        t2_arr = np.linspace(t_pert, t_tot, 400)
        y2     = sol2.sol(t2_arr)
        t_all  = np.concatenate([t1_arr, t2_arr])
        X_all  = np.concatenate([sol1.sol(t1_arr)[0], y2[0]])
        S_all  = np.concatenate([sol1.sol(t1_arr)[1], y2[1]])
        P_all  = np.concatenate([sol1.sol(t1_arr)[2], y2[2]])

    elif tipo == "Escalon en S0":
        sol2 = solve_ivp(lambda t, y: cstr_ode(t, y, D_ini, S0_new),
                         [t_pert, t_tot], y_p, max_step=0.1, dense_output=True)
        t2_arr = np.linspace(t_pert, t_tot, 400)
        y2     = sol2.sol(t2_arr)
        t_all  = np.concatenate([t1_arr, t2_arr])
        X_all  = np.concatenate([sol1.sol(t1_arr)[0], y2[0]])
        S_all  = np.concatenate([sol1.sol(t1_arr)[1], y2[1]])
        P_all  = np.concatenate([sol1.sol(t1_arr)[2], y2[2]])

    else:  # Pulso en D
        t_fin_p = t_pert + dur_pulso
        sol2a   = solve_ivp(lambda t, y: cstr_ode(t, y, D_new, S0),
                            [t_pert, t_fin_p], y_p, max_step=0.1, dense_output=True)
        y_pp    = sol2a.sol(t_fin_p)
        sol2b   = solve_ivp(lambda t, y: cstr_ode(t, y, D_ini, S0),
                            [t_fin_p, t_tot], y_pp, max_step=0.1, dense_output=True)
        ta  = np.linspace(t_pert,  t_fin_p, 150)
        tb  = np.linspace(t_fin_p, t_tot,   300)
        t_all = np.concatenate([t1_arr, ta, tb])
        X_all = np.concatenate([sol1.sol(t1_arr)[0], sol2a.sol(ta)[0], sol2b.sol(tb)[0]])
        S_all = np.concatenate([sol1.sol(t1_arr)[1], sol2a.sol(ta)[1], sol2b.sol(tb)[1]])
        P_all = np.concatenate([sol1.sol(t1_arr)[2], sol2a.sol(ta)[2], sol2b.sol(tb)[2]])

    with col2:
        fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
        fig.suptitle("CSTR - Respuesta dinamica: " + tipo, fontsize=11)
        for ax, arr, lbl, c in zip(axes, [X_all, S_all, P_all],
                                    ["X (g/L)", "S (g/L)", "P (g/L)"],
                                    ["blue", "green", "red"]):
            ax.plot(t_all, arr, color=c, lw=2)
            ax.axvline(t_pert, color='gray', ls='--', lw=1, label="Perturbacion")
            ax.set_ylabel(lbl); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        axes[2].set_xlabel("Tiempo (h)")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    if tipo in ["Escalon en D", "Pulso en D"] and D_new < D_wash_d:
        S_new_ee = Ks * D_new / (mu_max - D_new)
        X_new_ee = Y_XS * (S0 - S_new_ee)
        P_new_ee = Y_PS * (S0 - S_new_ee)
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown("**Nuevo EE esperado** (D=" + f"{D_new:.3f} 1/h): "
                    + f"X*={X_new_ee:.2f} g/L, S*={S_new_ee:.2f} g/L, P*={P_new_ee:.2f} g/L")
        st.markdown('</div>', unsafe_allow_html=True)


# ==================================================================
# UNIDAD 4 - CONTROL PID
# ==================================================================
elif unidad == "U4 - Control PID":
    st.markdown('<div class="unit-header">Unidad 4 - Control PID del Fermentador Continuo</div>',
                unsafe_allow_html=True)
    st.markdown("""
    **Objetivo:** mantener X* constante ante perturbaciones en S0, manipulando D.

    - Variable controlada: X (biomasa)
    - Variable manipulada: D (tasa de dilucion)
    - Perturbacion: escalon en S0

    $$u(t) = K_p\\,e + K_i\\int e\\,dt + K_d\\frac{de}{dt}, \\quad e = X_{sp} - X$$
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="param-box">', unsafe_allow_html=True)
        D_opt_c  = mu_max * (1 - np.sqrt(Ks / (Ks + S0)))
        S_ee_c0  = Ks * D_opt_c / (mu_max - D_opt_c)
        X_ee_c0  = Y_XS * (S0 - S_ee_c0)
        X_sp     = st.slider("Setpoint X*  (g/L)", 1.0, 20.0, float(X_ee_c0), 0.5)
        st.markdown("**Sintonia del PID**")
        Kp = st.slider("Kp  (proporcional)", 0.001, 0.200, 0.020, 0.001, format="%.3f")
        Ki = st.slider("Ki  (integral)",     0.000, 0.050, 0.005, 0.001, format="%.3f")
        Kd = st.slider("Kd  (derivativa)",   0.000, 0.100, 0.010, 0.001, format="%.3f")
        st.markdown("**Perturbacion**")
        S0_pert  = st.slider("S0 perturbado (g/L)", 10.0, 200.0, float(S0*0.7), 5.0)
        t_pert_c = st.slider("Tiempo de perturbacion (h)", 5, 50, 20)
        t_tot_c  = st.slider("Tiempo total (h)", 40, 200, 100)
        D_min_c  = 0.01
        D_max_c  = float(mu_max * S0 / (Ks + S0) * 0.95)
        st.markdown('</div>', unsafe_allow_html=True)

    # Simulacion PID con Euler
    dt    = 0.05
    t_arr = np.arange(0, t_tot_c, dt)
    n     = len(t_arr)

    X_sim = np.zeros(n); S_sim = np.zeros(n)
    P_sim = np.zeros(n); D_sim = np.zeros(n)
    X_sim[0] = X_ee_c0; S_sim[0] = S_ee_c0
    P_sim[0] = Y_PS * (S0 - S_ee_c0); D_sim[0] = D_opt_c

    integral = 0.0; prev_err = 0.0

    for i in range(1, n):
        t_now = t_arr[i]
        S0_now = S0_pert if t_now >= t_pert_c else S0
        Xc = X_sim[i-1]; Sc = max(S_sim[i-1], 0); Pc = P_sim[i-1]
        err = X_sp - Xc
        integral += err * dt
        # Anti-windup: limitar el integrador
        integral  = float(np.clip(integral, -5.0/max(Ki,1e-9), 5.0/max(Ki,1e-9)))
        deriv     = (err - prev_err) / dt
        D_new_pid = D_opt_c + Kp*err + Ki*integral + Kd*deriv
        D_new_pid = float(np.clip(D_new_pid, D_min_c, D_max_c))
        D_sim[i]  = D_new_pid
        prev_err  = err
        mu_c = mu_max * Sc / (Ks + Sc)
        X_sim[i] = max(Xc + dt * (mu_c - D_new_pid) * Xc, 0)
        S_sim[i] = Sc + dt * (D_new_pid*(S0_now - Sc) - mu_c*Xc/Y_XS)
        P_sim[i] = Pc + dt * ((alpha*mu_c + beta)*Xc - D_new_pid*Pc)

    with col2:
        fig = plt.figure(figsize=(8, 9))
        gs  = gridspec.GridSpec(4, 1, hspace=0.4)
        ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
        ax3 = fig.add_subplot(gs[2]); ax4 = fig.add_subplot(gs[3])

        ax1.plot(t_arr, X_sim, 'b-', lw=2, label="X (real)")
        ax1.axhline(X_sp, color='r', ls='--', lw=1.5, label=f"Setpoint={X_sp:.1f}")
        ax1.axvline(t_pert_c, color='gray', ls=':', lw=1)
        ax1.set_ylabel("X (g/L)"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
        ax1.set_title("Control PID - Biomasa (variable controlada)")

        ax2.plot(t_arr, S_sim, 'g-', lw=2)
        ax2.axvline(t_pert_c, color='gray', ls=':', lw=1)
        ax2.set_ylabel("S (g/L)"); ax2.grid(True, alpha=0.3)

        ax3.plot(t_arr, P_sim, 'r-', lw=2)
        ax3.axvline(t_pert_c, color='gray', ls=':', lw=1)
        ax3.set_ylabel("P (g/L)"); ax3.grid(True, alpha=0.3)

        ax4.plot(t_arr, D_sim, 'm-', lw=2, label="D (manipulada)")
        ax4.axhline(D_opt_c, color='gray', ls='--', lw=1, label=f"D_opt={D_opt_c:.3f}")
        ax4.axvline(t_pert_c, color='gray', ls=':', lw=1, label="Perturbacion")
        ax4.set_ylabel("D (1/h)"); ax4.set_xlabel("Tiempo (h)")
        ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)
        fig.suptitle(f"PID: Kp={Kp}  Ki={Ki}  Kd={Kd}", fontsize=10)
        st.pyplot(fig); plt.close()

    X_final  = float(np.mean(X_sim[-50:]))
    err_abs  = abs(X_final - X_sp)
    err_pct  = err_abs / X_sp * 100
    D_final  = float(D_sim[-1])

    st.markdown('<div class="result-box">', unsafe_allow_html=True)
    st.markdown(
        "**Diagnostico del controlador:**\n"
        "| Metrica | Valor |\n|---------|-------|\n"
        "| Setpoint X* | " + f"{X_sp:.2f} g/L |\n"
        "| X final (promedio) | " + f"{X_final:.2f} g/L |\n"
        "| Error en regimen | " + f"{err_abs:.3f} g/L ({err_pct:.1f}%) |\n"
        "| D final | " + f"{D_final:.4f} 1/h |"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    if err_pct > 5.0:
        st.markdown("Advertencia: error > 5%. Aumenta Ki para eliminar el offset en regimen permanente.",
                    unsafe_allow_html=False)
