# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Uniform-load Terzaghi-style test: unstabilized equal-order Q1-Q1.
# Educational experiments inspired by White and Borja (2008).
# https://doi.org/10.1016/j.cma.2008.05.015
# This is not a pressure-stabilization implementation.

import numpy as np
import matplotlib.pyplot as plt

from mpi4py import MPI
from petsc4py import PETSc

import gmsh
import meshio
import basix.ufl
import ufl

from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from dolfinx.io import XDMFFile


# ---------------- Physical tags ----------------
LEFT_TAG = 1
RIGHT_TAG = 2
BOTTOM_TAG = 3
TOP_TAG = 4
DOMAIN_TAG = 5


# ---------------- User inputs: Terzaghi-style uniform load, Q1-Q1 ----------------
L_domain = 1.0
H_domain = 1.0
Nel = 100               # 10 x 10, so Delta x = Delta y = 0.1 m

K_bulk = 1.0e8          # Bulk modulus of soil skeleton [Pa]
mu = 5.0e7              # Shear modulus of soil skeleton [Pa]

# These values keep the first step nearly undrained, without making the
# equal-order Q1-Q1 algebraic system too ill-conditioned.
K_s = 1.0e11            # Intrinsic bulk modulus of solid constituent [Pa]
K_w = 2.0e10            # Intrinsic bulk modulus of water constituent [Pa]

rho_s = 2.7e3           # [kg/m^3]
rho_w = 1.0e3           # [kg/m^3]
phi = 0.35

k = 1.0e-15             # Intrinsic permeability [m^2]
mu_w = 1.0e-3           # Dynamic viscosity of water [Pa s]
k_over_mu = k / mu_w

gravity_value = np.array([0.0, 0.0], dtype=np.float64)
# q_flux_value = 0.0

t0 = 0.0
t1 = 1.0e-6
num_steps = 1

footing_width = L_domain
footing_center = 0.5 * L_domain

# Uniform Terzaghi load over the whole top boundary.
traction_value = np.array([0.0, -1.0e6], dtype=np.float64)
pressure_scale = abs(traction_value[1])
plot_times = [t1]
scale = 200.0


# ---------------- Gmsh mesh ----------------
def create_geometry(Lx, Ly, nx, ny):
    """
    Rectangular saturated soil body for a Terzaghi-style loading:
        width  = 1 m
        depth  = 1 m

    Uniform load on the entire top boundary.
    """
    gmsh.initialize()
    try:
        gmsh.model.add("model_problem_2_uniform_load_terzaghi_Q1Q1")

        lc = min(Lx / nx, Ly / ny)

        p1 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, lc)
        p2 = gmsh.model.geo.addPoint(Lx, 0.0, 0.0, lc)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0.0, lc)
        p4 = gmsh.model.geo.addPoint(0.0, Ly, 0.0, lc)

        bottom = gmsh.model.geo.addLine(p1, p2)
        right = gmsh.model.geo.addLine(p2, p3)
        top = gmsh.model.geo.addLine(p3, p4)
        left = gmsh.model.geo.addLine(p4, p1)

        loop = gmsh.model.geo.addCurveLoop([bottom, right, top, left])
        surface = gmsh.model.geo.addPlaneSurface([loop])

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [left], LEFT_TAG)
        gmsh.model.setPhysicalName(1, LEFT_TAG, "left")

        gmsh.model.addPhysicalGroup(1, [right], RIGHT_TAG)
        gmsh.model.setPhysicalName(1, RIGHT_TAG, "right")

        gmsh.model.addPhysicalGroup(1, [bottom], BOTTOM_TAG)
        gmsh.model.setPhysicalName(1, BOTTOM_TAG, "bottom")

        gmsh.model.addPhysicalGroup(1, [top], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, "top")

        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, "domain")

        gmsh.model.mesh.setTransfiniteCurve(bottom, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(top, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(left, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(right, ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface)
        gmsh.model.mesh.setRecombine(2, surface)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)

        gmsh.model.mesh.generate(2)

        mesh_file = "model_problem_2_mesh_Q1Q1.msh"
        gmsh.write(mesh_file)

    finally:
        gmsh.finalize()

    return mesh_file


def build_dolfinx_mesh_from_msh(mesh_file):
    msh = meshio.read(mesh_file)

    if "quad" not in msh.cells_dict:
        raise ValueError("No quadrilateral cells found in mesh.")

    cell_type = "quad"

    cells_2d = msh.cells_dict[cell_type]
    domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

    meshio.write(
        "model_problem_2_mesh_Q1Q1.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[(cell_type, cells_2d)],
            cell_data={"name_to_read": [domain_data]},
        ),
    )

    if "line" not in msh.cells_dict:
        raise ValueError("No line cells found for boundary facet tags.")

    facet_cells = msh.cells_dict["line"]
    facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

    meshio.write(
        "model_problem_2_facets_Q1Q1.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[("line", facet_cells)],
            cell_data={"name_to_read": [facet_data]},
        ),
    )

    with XDMFFile(MPI.COMM_WORLD, "model_problem_2_mesh_Q1Q1.xdmf", "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
        cell_tags = xdmf.read_meshtags(domain, name="Grid")

    domain.topology.create_connectivity(
        domain.topology.dim - 1,
        domain.topology.dim,
    )

    with XDMFFile(MPI.COMM_WORLD, "model_problem_2_facets_Q1Q1.xdmf", "r") as xdmf:
        facet_tags = xdmf.read_meshtags(domain, name="Grid")

    return domain, cell_tags, facet_tags


n_side = int(np.sqrt(Nel))
if n_side * n_side != Nel:
    raise ValueError("Nel must be a perfect square: 1, 4, 9, 16, ...")

mesh_file = create_geometry(L_domain, H_domain, n_side, n_side)
domain, cell_tags, facet_tags = build_dolfinx_mesh_from_msh(mesh_file)

coords = domain.geometry.x[:, :2].copy()
Nnode = coords.shape[0]


# ---------------- Function space ----------------
# Equal-order element:
#     displacement: linear vector Lagrange
#     pore pressure: linear scalar Lagrange
#
# This Q1-Q1 pair does not satisfy the mixed stability condition in the
# nearly-undrained limit, so pressure oscillations can appear.
Ve = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(2,))
Qe = basix.ufl.element("Lagrange", domain.basix_cell(), 1)

W = fem.functionspace(domain, basix.ufl.mixed_element([Ve, Qe]))

w = fem.Function(W)
w_old = fem.Function(W)

u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
u_old, p_old = ufl.split(w_old)


# ---------------- Material parameters ----------------
lmbda = (3.0 * K_bulk - 2.0 * mu) / 3.0
B_biot = 1.0 - K_bulk / K_s
M_biot = 1.0 / ((B_biot - phi) / K_s + phi / K_w)
rho = (1.0 - phi) * rho_s + phi * rho_w

dt = (t1 - t0) / num_steps

load = fem.Constant(domain, PETSc.ScalarType(1.0))
traction = fem.Constant(domain, traction_value.astype(PETSc.ScalarType))
gravity = fem.Constant(domain, gravity_value.astype(PETSc.ScalarType))
body_force = fem.Constant(domain, (rho * gravity_value).astype(PETSc.ScalarType))
# q_flux = fem.Constant(domain, PETSc.ScalarType(q_flux_value))


def eps(a):
    return ufl.sym(ufl.grad(a))


def sigma(a):
    return 2.0 * mu * eps(a) + lmbda * ufl.tr(eps(a)) * ufl.Identity(2)


# ---------------- Measures ----------------
tdim = domain.topology.dim
fdim = tdim - 1

dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 3})
ds = ufl.Measure(
    "ds",
    domain=domain,
    subdomain_data=facet_tags,
    metadata={"quadrature_degree": 12},
)


# ---------------- Boundary conditions: Terzaghi-style ----------------
left_facets = facet_tags.find(LEFT_TAG)
right_facets = facet_tags.find(RIGHT_TAG)
bottom_facets = facet_tags.find(BOTTOM_TAG)
top_facets = facet_tags.find(TOP_TAG)

Vx, _ = W.sub(0).sub(0).collapse()
Vy, _ = W.sub(0).sub(1).collapse()
Qp, _ = W.sub(1).collapse()

zero_x = fem.Function(Vx)
zero_y = fem.Function(Vy)
zero_p = fem.Function(Qp)

bc_left_x = fem.dirichletbc(
    zero_x,
    fem.locate_dofs_topological((W.sub(0).sub(0), Vx), fdim, left_facets),
    W.sub(0).sub(0),
)
bc_right_x = fem.dirichletbc(
    zero_x,
    fem.locate_dofs_topological((W.sub(0).sub(0), Vx), fdim, right_facets),
    W.sub(0).sub(0),
)
bc_bottom_y = fem.dirichletbc(
    zero_y,
    fem.locate_dofs_topological((W.sub(0).sub(1), Vy), fdim, bottom_facets),
    W.sub(0).sub(1),
)
bc_top_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_topological((W.sub(1), Qp), fdim, top_facets),
    W.sub(1),
)

bcs = [bc_left_x, bc_right_x, bc_bottom_y, bc_top_p]


# ---------------- Weak form ----------------
F = (
    ufl.inner(eps(v), sigma(u)) * dx
    - ufl.div(v) * B_biot * p * dx
    - ufl.inner(v, body_force) * dx
    # Uniform traction on full top boundary (Terzaghi uniform load).
    - load * ufl.inner(v, traction) * ds(TOP_TAG)
    + q * (1.0 / M_biot) * ((p - p_old) / dt) * dx
    + q * B_biot * ufl.div((u - u_old) / dt) * dx
    + k_over_mu * ufl.inner(ufl.grad(q), ufl.grad(p)) * dx
    - k_over_mu * rho_w * ufl.inner(ufl.grad(q), gravity) * dx
    # - q * q_flux * ds(BOTTOM_TAG)
    # - q * q_flux * ds(LEFT_TAG)
    # - q * q_flux * ds(RIGHT_TAG)
)

a = ufl.lhs(F)
L = ufl.rhs(F)

problem = fem_petsc.LinearProblem(
    a,
    L,
    bcs=bcs,
    u=w,
    petsc_options_prefix="model_problem_2_Q1Q1_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
)


# ---------------- DOF helpers ----------------
Vu_norm, Vu_norm_to_W = W.sub(0).collapse()
Qp_norm, Qp_norm_to_W = W.sub(1).collapse()

p_profile_coords = Qp_norm.tabulate_dof_coordinates()[:, :2]
p_profile_x_values = np.unique(np.round(p_profile_coords[:, 0], decimals=12))
p_profile_x = p_profile_x_values[np.argmin(np.abs(p_profile_x_values - footing_center))]
p_profile_local = np.where(np.isclose(p_profile_coords[:, 0], p_profile_x))[0]
p_profile_local = p_profile_local[
    np.argsort(H_domain - p_profile_coords[p_profile_local, 1])
]
p_profile_z_over_h = (H_domain - p_profile_coords[p_profile_local, 1]) / H_domain


def structured_pressure_grid(point_coords, point_values):
    x_values = np.unique(
        np.round(point_coords[:, 0], decimals=8)
    )
    y_values = np.unique(
        np.round(point_coords[:, 1], decimals=8)
    )

    X, Y = np.meshgrid(x_values, y_values)
    P = np.full_like(X, np.nan, dtype=np.float64)

    x_to_i = {x: i for i, x in enumerate(x_values)}
    y_to_i = {y: i for i, y in enumerate(y_values)}

    for Xp, value in zip(point_coords, point_values):
        ix = x_to_i[np.round(Xp[0], 8)]
        iy = y_to_i[np.round(Xp[1], 8)]
        P[iy, ix] = value

    if np.isnan(P).any():
        raise ValueError(
            "Pressure points do not form a complete structured grid."
        )

    return X, Y, P


# ---------------- ParaView output helpers ----------------
Vu_vis_e = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(2,))
Qp_vis_e = basix.ufl.element("Lagrange", domain.basix_cell(), 1)

Vu_out = fem.functionspace(domain, Vu_vis_e)
Qp_out = fem.functionspace(domain, Qp_vis_e)

u_out = fem.Function(Vu_out)
u_out.name = "displacement"

p_out = fem.Function(Qp_out)
p_out.name = "pore_pressure"


def update_output_functions():
    u_out.interpolate(w.sub(0))
    p_out.interpolate(w.sub(1))
    u_out.x.scatter_forward()
    p_out.x.scatter_forward()


# ---------------- Time stepping ----------------
time_hist = [t0]
d_norm_hist = [0.0]
p_norm_hist = [0.0]
pressure_profile = None
pressure_field = None
top_uy_snapshots = {}

with XDMFFile(MPI.COMM_WORLD, "model_problem_2_results_Q1Q1.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)

    update_output_functions()
    xdmf.write_function(u_out, t0)
    xdmf.write_function(p_out, t0)

    for step in range(num_steps):
        t = t0 + (step + 1) * dt

        problem.solve()
        w.x.scatter_forward()

        time_hist.append(t)
        d_norm_hist.append(np.linalg.norm(w.x.array[Vu_norm_to_W]))
        p_norm_hist.append(np.linalg.norm(w.x.array[Qp_norm_to_W]))

        p_profile_values = w.x.array[Qp_norm_to_W[p_profile_local]].copy()
        pressure_profile = {
            "time": t,
            "x": p_profile_x,
            "z_over_h": p_profile_z_over_h.copy(),
            "p_over_w": p_profile_values / pressure_scale,
        }
        pressure_field = {
            "time": t,
            "coords": p_profile_coords.copy(),
            "values": w.x.array[Qp_norm_to_W].copy(),
        }

        if any(np.isclose(t, target) for target in plot_times):
            top_uy_snapshots[float(round(t, 12))] = w.x.array[Vu_norm_to_W].copy()

        update_output_functions()
        xdmf.write_function(u_out, t)
        xdmf.write_function(p_out, t)

        if step != num_steps - 1:
            w_old.x.array[:] = w.x.array
            w_old.x.scatter_forward()


# ---------------- Residual check ----------------
fixed_dofs = np.unique(np.concatenate([bc.dof_indices()[0] for bc in bcs]))

R_vec = fem_petsc.assemble_vector(fem.form(ufl.action(a, w) - L))
R_vec.assemble()
R = R_vec.array.copy()

free_dofs = np.setdiff1d(np.arange(len(R)), fixed_dofs)


# ---------------- Output and plot ----------------
if MPI.COMM_WORLD.rank == 0:
    print("************************************ FEniCSx Terzaghi Uniform Load: Q1-Q1 ************************************")
    print(f"Nel = {Nel}, nodes = {Nnode}, elements per side = {n_side}")
    print(f"B = {B_biot:.6e}")
    print(f"M = {M_biot:.6e} Pa")
    print(f"k / mu_w = {k_over_mu:.6e}")
    print(f"dt = {dt:.6e} s")

    print("\nMaximum residual on free DOFs:")
    print(np.max(np.abs(R[free_dofs])))

    print("\nTime history:")
    print(" t [s]             ||d||           ||p||")
    print("------------------------------------------------")
    for t, dn, pn in zip(time_hist, d_norm_hist, p_norm_hist):
        print(f"{t:14.6e}   {dn:14.6e}   {pn:14.6e}")

    if pressure_profile is not None:
        print("\nCenterline pressure profile:")
        print(
            f"time = {pressure_profile['time']:.6e} s, "
            f"x = {pressure_profile['x']:.6e} m"
        )
        print(
            "p / w range = "
            f"[{np.min(pressure_profile['p_over_w']):.6e}, "
            f"{np.max(pressure_profile['p_over_w']):.6e}]"
        )

        plt.figure(figsize=(4.5, 5.0))
        plt.plot(
            pressure_profile["p_over_w"],
            pressure_profile["z_over_h"],
            "k-o",
            linewidth=1.8,
            markersize=4,
        )
        plt.axvline(1.0, color="0.5", linestyle="--", linewidth=1.0)
        plt.xlabel("p / w")
        plt.ylabel("z / h")
        plt.title(
            "Terzaghi pressure profile at "
            f"t = {pressure_profile['time']:.3e} s"
        )
        plt.xlim(-0.2, 2.2)
        plt.ylim(0.0, 1.0)
        plt.gca().invert_yaxis()
        plt.grid(True, linewidth=0.4, alpha=0.5)
        plt.tight_layout()
        plt.savefig(
            "gmsh_fenicsx_terzaghi_uniform_load_pressure_profile_q1q1.png",
            dpi=200,
        )

    if pressure_field is not None:
        Xp, Yp, Pp = structured_pressure_grid(
            pressure_field["coords"],
            pressure_field["values"],
        )

        print("\nPressure field range for color plot:")
        print(f"[{np.min(Pp):.6e}, {np.max(Pp):.6e}] Pa")

        plt.figure(figsize=(7, 5))
        contour = plt.pcolormesh(
            Xp,
            Yp,
            Pp,
            shading="auto",
            cmap="jet",
        )
        plt.plot(Xp, Yp, "k-", linewidth=0.45)
        plt.plot(Xp.T, Yp.T, "k-", linewidth=0.45)
        plt.colorbar(contour, label="Pore Pressure [Pa]")
        plt.xlabel("x [m]")
        plt.ylabel("y [m]")
        plt.title(
            "Terzaghi Q1-Q1 pore pressure distribution at "
            f"t = {pressure_field['time']:.3e} s"
        )
        plt.axis("equal")
        plt.tight_layout()
        plt.savefig(
            "gmsh_fenicsx_terzaghi_uniform_load_pressure_distribution_q1q1.png",
            dpi=200,
        )

    plt.show()
