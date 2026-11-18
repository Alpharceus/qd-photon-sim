// Explain entry: dot-waveguide coupling (#/explain/wg-coupling, wg-ui-2). A short derivation in Scully-Zubairy notation:
// the Hamiltonian, the Weisskopf-Wigner rate into the guided mode, F_wg with the energy-normalised area and the
// frozen-index group index, beta, the taper as a two-mode unitary with a Loudon vacuum port, and why linear loss changes
// the brightness only. Static text: nothing is computed here; the Composer's hybrid structure runs the numbers.
import { h, clear } from "../../ui/dom.js";
import { tex, richText } from "../../ui/math.js";
import { icon } from "../../ui/icons.js";

const STEPS = [
  {
    id: "hamiltonian", title: "1. Hamiltonian",
    text: String.raw`Two-level dot with upper level $|a\rangle$, lower level $|b\rangle$, $\sigma_+ = |a\rangle\langle b|$, dipole matrix element $\wp$ and transition frequency $\omega_{ab}$. The guided continuum of the III-V beam has operators $a_d(\omega)$ for the two directions $d = R, L$, with $[a_d(\omega), a_d^\dagger(\omega')] = \delta(\omega - \omega')$. Everything that is not the guided mode (radiation modes, the substrate) is the background reservoir $H_{\mathrm{rad}}$.`,
    eq: String.raw`H = \hbar\omega_{ab}\,\sigma_+\sigma_- + \sum_{d=R,L}\int d\omega\,\hbar\omega\,a_d^\dagger(\omega)a_d(\omega) + \hbar\sum_{d}\int d\omega\,\big[g_d(\omega)\,\sigma_+ a_d(\omega) + \mathrm{h.c.}\big] + H_{\mathrm{rad}} + H_{\mathrm{ph}}`,
  },
  {
    id: "coupling", title: "2. Coupling constant of the guided mode",
    text: String.raw`The guided field at the dot is $\mathbf E(\mathbf r) = \mathbf e(\boldsymbol\rho)\,e^{ikz}$, normalised per unit length by $\int \varepsilon_r|\mathbf e|^2 d^2\rho = 1$ (all three components, including the longitudinal one). Quantising in a length $L$ and passing to the continuum gives, with $v_g = c/n_g$:`,
    eq: String.raw`g_d(\omega) = -\frac{\boldsymbol\wp\cdot\mathbf e_d(\boldsymbol\rho_d)}{\hbar}\sqrt{\frac{\hbar\omega}{4\pi\varepsilon_0 v_g}}`,
  },
  {
    id: "ww", title: "3. Weisskopf-Wigner rate and the waveguide Purcell factor",
    text: String.raw`In the Markov approximation (flat $g_d$ over the linewidth, away from a band edge) each direction decays at $\Gamma_d = 2\pi|g_d(\omega_{ab})|^2$, and $\Gamma_{\mathrm{wg}} = \Gamma_R + \Gamma_L$. Dividing by the bulk rate in the host, $\Gamma_0 = n\,\wp^2\omega^3/(3\pi\varepsilon_0\hbar c^3)$, gives the two-direction guided-mode factor. $A_{\mathrm{eff}}$ is the energy-normalised area at the dot for the dipole direction $\hat{\boldsymbol\wp}$, and $n$ is the III-V host index at the dot.`,
    eq: String.raw`F_{\mathrm{wg}} \equiv \frac{\Gamma_{\mathrm{wg}}}{\Gamma_0} = \frac{3}{4\pi}\Big(\frac{\lambda}{n}\Big)^2\frac{n_{\mathrm g}}{n}\,\frac{1}{A_{\mathrm{eff}}},\qquad A_{\mathrm{eff}} = \frac{\int \varepsilon_r|\mathbf e|^2 d^2\rho}{\varepsilon_r(\boldsymbol\rho_d)\,|\hat{\boldsymbol\wp}\cdot\mathbf e(\boldsymbol\rho_d)|^2}`,
    note: String.raw`Which $n_{\mathrm g}$: the area uses the non-dispersive energy $\int\varepsilon_r|\mathbf e|^2$, so the group index must be the frozen-index one (waveguide dispersion only, every material index held at its value at $\lambda$). Mixing the material-dispersive $n_{\mathrm g}$ with the non-dispersive energy counts dispersion twice (about +17 % for a GaAs beam on SiN at 930 nm). The material-dispersive $n_{\mathrm g}$ is the right one for propagation and time of flight only.`,
  },
  {
    id: "beta", title: "4. The share into the guide, and the direction",
    text: String.raw`The background reservoir decays at $\Gamma_0 F_{\mathrm{bg}}$. $F_{\mathrm{bg}}$ cannot come from a 2D cross-section solve: it needs a 3D dipole calculation, so it is entered and its class range is carried as the uncertainty of $\beta$. A linear dipole in a mirror-symmetric guide sends half each way, $f_{\mathrm{dir}} = 1/2$; a back mirror or a chiral transition changes that.`,
    eq: String.raw`\Gamma = \Gamma_0\,(F_{\mathrm{bg}} + F_{\mathrm{wg}}),\qquad \beta = \frac{F_{\mathrm{wg}}}{F_{\mathrm{bg}} + F_{\mathrm{wg}}},\qquad \beta_R = f_{\mathrm{dir}}\,\beta`,
  },
  {
    id: "state", title: "5. The emitted photon",
    text: String.raw`With the dot prepared in $|a\rangle$, Weisskopf-Wigner gives $c_a(t) = e^{-\Gamma t/2}$ and a single-photon wavepacket in direction $R$; in input-output form $a_{R,\mathrm{out}}(t) = a_{R,\mathrm{in}}(t) - i\sqrt{\Gamma_R}\,\sigma_-(t)$, so the guided field's correlations are those of $\sigma_-$ with the new $\Gamma$. The existing solvers need no change.`,
    eq: String.raw`|\psi\rangle_R = \sqrt{\beta_R}\int dt\,\xi(t)\,a_R^\dagger(t)|0\rangle,\qquad \xi(t) = \sqrt{\Gamma}\,e^{-\Gamma t/2 - i\omega_{ab}t}\,\Theta(t)`,
  },
  {
    id: "taper", title: "6. The taper is a beam splitter",
    text: String.raw`Two local modes along the taper (1: III-V-like, 2: chip-like) obey coupled-mode equations; their solution is a unitary on $(a_1, a_2)$ whose chip-mode input is vacuum. For a width taper swept through the phase-matching point, the adiabatic-following probability is the Landau-Zener form, with $2\kappa$ the minimum supermode splitting; the tip overlap multiplies it. The form needs $\kappa L$ well above 1: the Composer flags a taper outside that range.`,
    eq: String.raw`a_{2,\mathrm{out}} = t\,a_{1,\mathrm{in}} + r'\,a_{2,\mathrm{in}},\quad \eta_{\mathrm t} = |t|^2,\qquad \eta_{\mathrm t} \approx 1 - \exp\!\Big(-\frac{2\pi\kappa^2}{|d\Delta\beta/dz|}\Big)`,
  },
  {
    id: "loss", title: "7. Loss changes the brightness only",
    text: String.raw`Every non-unitary part (scattering at the taper, propagation loss $\eta_{\mathrm{prop}} = 10^{-\alpha L/10}$, the off-chip coupler) is a beam splitter with a vacuum port. A loss $\eta$ maps $\langle n\rangle \to \eta\langle n\rangle$ and leaves the normalised correlations unchanged: $g^{(2)}(0)$ and the two-photon overlap $I$ are untouched; the raw $g^{(2)}$ and the raw visibility degrade only through the signal-to-background ratio. The brightness carries the setup's polarisation factor $\eta_{\mathrm{pol}}$ and the phonon-sideband filter factor $Z_{\mathrm{filt}}$ as for every structure; with an out-coupler ($\eta_{\mathrm{coup,out}} < 1$) it is the brightness after the out-coupler, with $\eta_{\mathrm{coup,out}} = 1$ the on-chip number at the mesh input.`,
    eq: String.raw`a_{\mathrm{out}} = \sqrt{\eta}\,a_{\mathrm{in}} + i\sqrt{1-\eta}\,v,\qquad \eta_{\mathrm{chip,out}} = \underbrace{f_{\mathrm{dir}}\,\eta_{\mathrm t}\,\eta_{\mathrm{prop}}}_{\eta_{\mathrm{chip}}}\,\eta_{\mathrm{coup,out}},\qquad B_{\mathrm{chip}} = n_{\mathrm{ph}}\,\eta_{\mathrm{pol}}\,\beta\,\eta_{\mathrm{chip,out}}\,Z_{\mathrm{filt}}`,
  },
  {
    id: "off", title: "8. Coupling OFF",
    text: String.raw`The OFF state is a counterfactual: the same dot with $g_d \to 0$, so the guided mode leaves the reservoir and everything else (dot, host, $F_{\mathrm{bg}}$, temperature, drive) is unchanged. Then $\Gamma = \Gamma_0 F_{\mathrm{bg}}$, $\beta = 0$ and the on-chip brightness is 0. Its lifetime is the lifetime with only the background channel; it equals a measurable no-structure lifetime only at $F_{\mathrm{bg}} = 1$.`,
    eq: String.raw`\frac{\tau_{\mathrm{off}}}{\tau_{\mathrm{on}}} = \frac{\Gamma_0 (F_{\mathrm{bg}} + F_{\mathrm{wg}}) + k_{\mathrm{nr}}}{\Gamma_0 F_{\mathrm{bg}} + k_{\mathrm{nr}}}`,
  },
];

const SOURCES = [
  "M. O. Scully and M. S. Zubairy, Quantum Optics (Cambridge, 1997), ch. 6: notation and the Weisskopf-Wigner treatment.",
  "K. J. Blow, R. Loudon, S. J. D. Phoenix and T. J. Shepherd, Phys. Rev. A 42, 4102 (1990): continuum field operators.",
  "G. Lecamp, P. Lalanne and J. P. Hugonin, Phys. Rev. Lett. 99, 023902 (2007); V. S. C. Manga Rao and S. Hughes, Phys. Rev. B 75, 205437 (2007): the waveguide Purcell factor.",
  "P. Lodahl, S. Mahmoodian and S. Stobbe, Rev. Mod. Phys. 87, 347 (2015): beta, waveguide Purcell, chiral coupling.",
  "R. Loudon, The Quantum Theory of Light, 3rd ed. (Oxford, 2000); S. M. Barnett, J. Jeffers, A. Gatti and R. Loudon, Phys. Rev. A 57, 2134 (1998): loss as a vacuum-port beam splitter.",
  "M. Davanco et al., Nat. Commun. 8, 889 (2017): GaAs nanobeam with InAs dots on Si₃N₄, adiabatic mode transformer.",
  "M. R. Stern, IEE Proc. J 135, 56 (1988): the semi-vectorial finite-difference mode solver behind the cross-section numbers.",
];

export function mount(body) {
  clear(body).append(h("div.xp-wg",
    h("p.xp-lede", richText(String.raw`How a quantum dot in a III-V nanobeam emits into a guided mode and hands the photon to a SiN or LiNbO$_3$ chip guide. The Composer's hybrid waveguide structure computes every number below from the cross-section; this page states the model.`)),
    h("ol.xp-steps", STEPS.map((s) => h("li.xp-step", { dataset: { step: s.id } },
      h("h2.engrave", s.title),
      h("p", richText(s.text)),
      h("div.xp-eq", tex(s.eq, { display: true })),
      s.note ? h("p.xp-note", icon("info", { size: 13 }), richText(s.note)) : null))),
    h("p.xp-try", h("a", { href: "#/compose/example-gaas-on-sin" }, "Open a dot on a SiN chip in the Composer"), " and switch the coupling off to see the counterfactual."),
    h("section.xp-sources", h("h2.engrave", "Sources"), h("ul", SOURCES.map((x) => h("li", richText(x)))))));
}
