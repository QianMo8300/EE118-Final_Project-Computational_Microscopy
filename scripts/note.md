Phase 2 Conclusion
Using the angular spectrum method, I numerically propagated the specimen and background fields separately over a depth range of −10 to +10 µm, then normalized the propagated fields at each depth. 
Based on visual inspection, I selected z* = −10 µm as the focal plane. At this depth, the central cell cluster exhibits more distinguishable circular boundaries and internal granular structures than at z = 0.


\subsection{DC-Only Phase Contrast Model}

In Step 3.2, we use a simplified DC-only model to separate the complex optical field into its unscattered and scattered components:

\begin{equation}
    U_0 = \operatorname{mean}(U)
\end{equation}

\begin{equation}
    U_{\mathrm{sc}} = U - U_0
\end{equation}

In Step 3.3, we apply an ideal phase plate that shifts the unscattered reference field by $\pi/2$ while leaving the scattered field unchanged:

\begin{equation}
    U_{\mathrm{PC}} = e^{i\pi/2}U_0 + U_{\mathrm{sc}}
    = iU_0 + U_{\mathrm{sc}}
\end{equation}

This implements the ideal $\pi/2$ phase shift of the reference field within our simplified DC-only model.

However, it is important to note that the DC component is only an approximation of the physical unscattered field. In a real phase-contrast microscope, the unscattered light is not necessarily confined to a single Fourier pixel.


### Brightfield and Phase-Contrast Comparison

At the selected focal plane of \(z^*=-10\,\mu\mathrm{m}\), I computed the brightfield intensity as \(I_{\mathrm{BF}}=|U|^2\). For ideal phase contrast, I separated the complex field into a DC reference component and a spatially varying component, then applied a \(\pi/2\) phase shift only to the reference component.

The central cell cluster becomes noticeably brighter relative to its surroundings in the phase-contrast image, making its overall boundary more distinguishable. This occurs because the phase shift changes the interference between the reference and scattered fields, converting phase variations into intensity contrast. However, some fine internal structures remain more visible in the brightfield image. The phase-contrast result also contains residual background artifacts, and the DC-only separation is an approximation of the physical unscattered field.