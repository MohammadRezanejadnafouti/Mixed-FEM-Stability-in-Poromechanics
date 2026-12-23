# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Zero-mobility oedometer diagnostic: perturbed Q4P4 versus Q9P4.
# Educational experiments inspired by White and Borja (2008).
# https://doi.org/10.1016/j.cma.2008.05.015
# This is not a pressure-stabilization implementation.

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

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


# ---------------- User inputs: Terzaghi-style oedometer test ----------------
L_domain = 0.05
H_domain = 0.025
Nel = 81                # Must be a perfect square: 1, 4, 9, 16, ...

E = 3.0e7
nu = 0.30
alpha = 1.0
# Use zero permeability for the first-step undrained response.
k_over_mu = 0.0

t0 = 0.0
t1 = 1.0e-8
num_steps = 1
profile_step = 1        # first step after sudden loading: t = 0+

traction_value = np.array([0.0, -20.0], dtype=np.float64)
scale = 250000.0

# A finite-width model with free sides can laterally expand. The classical
# Terzaghi one-dimensional column, and the paper-style comparison plot, are
# better reproduced by using the vertical sides as symmetry/roller cuts.
USE_SIDE_ROLLERS_FOR_PAPER_PROFILE = True
PROFILE_X_FRACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

# In a perfectly symmetric column with a direct solver, the unstable Q1-Q1
# pressure mode may remain unexcited. This checkerboard source perturbation is
# only used in the Q4P4 run to expose the spurious pressure mode.
TRIGGER_Q4P4_CHECKERBOARD_SOURCE = True
Q4P4_CHECKERBOARD_SOURCE_AMPLITUDE = 2.0e-1


# ---------------- Gmsh mesh ----------------
def create_geometry(Lx, Ly, nx, ny):
    """
    Rectangular Terzaghi-style column:
        bottom: y = 0
        top   : y = Ly
        left  : x = 0
        right : x = Lx
    """
    gmsh.initialize()
    try:
        gmsh.model.add("terzaghi_oedometer_rectangle")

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
        gmsh.model.mesh.generate(2)

        mesh_file = "terzaghi_oedometer_mesh.msh"
        gmsh.write(mesh_file)

    finally:
        gmsh.finalize()

    return mesh_file


def build_dolfinx_mesh_from_msh(mesh_file):
    msh = meshio.read(mesh_file)

    if "quad" in msh.cells_dict:
        cell_type = "quad"
    elif "triangle" in msh.cells_dict:
        cell_type = "triangle"
    else:
        raise ValueError("No quad or triangle cells found in mesh.")

    cells_2d = msh.cells_dict[cell_type]
    domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

    meshio.write(
        "terzaghi_oedometer_mesh.xdmf",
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
        "terzaghi_oedometer_facets.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[("line", facet_cells)],
            cell_data={"name_to_read": [facet_data]},
        ),
    )

    with XDMFFile(MPI.COMM_WORLD, "terzaghi_oedometer_mesh.xdmf", "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
        cell_tags = xdmf.read_meshtags(domain, name="Grid")

    domain.topology.create_connectivity(
        domain.topology.dim - 1,
        domain.topology.dim,
    )

    with XDMFFile(MPI.COMM_WORLD, "terzaghi_oedometer_facets.xdmf", "r") as xdmf:
        facet_tags = xdmf.read_meshtags(domain, name="Grid")

    return domain, cell_tags, facet_tags


def parent_dofs_at_nodes(subspace, node_coords):
    Vc, sub_to_parent = subspace.collapse()
    dof_coords = Vc.tabulate_dof_coordinates()[:, :2]

    parent = np.zeros(len(node_coords), dtype=np.int32)
    for i, X in enumerate(node_coords):
        j = np.argmin(np.linalg.norm(dof_coords - X, axis=1))
        parent[i] = int(sub_to_parent[j])

    return parent


def ordered_cell_indices(cell_indices, xy):
    pts = xy[cell_indices]
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return cell_indices[np.argsort(angles)]


def solve_oedometer_case(domain, facet_tags, u_degree, case_name):
    coords = domain.geometry.x[:, :2].copy()
    Nnode = coords.shape[0]

    Ve = basix.ufl.element("Lagrange", domain.basix_cell(), u_degree, shape=(2,))
    Qe = basix.ufl.element("Lagrange", domain.basix_cell(), 1)
    W = fem.functionspace(domain, basix.ufl.mixed_element([Ve, Qe]))

    w = fem.Function(W)
    w_old = fem.Function(W)

    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    u_old, p_old = ufl.split(w_old)

    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    dt = (t1 - t0) / num_steps

    load = fem.Constant(domain, PETSc.ScalarType(1.0))
    traction = fem.Constant(domain, traction_value.astype(PETSc.ScalarType))

    def eps(a):
        return ufl.sym(ufl.grad(a))

    def sigma(a):
        return 2.0 * mu * eps(a) + lmbda * ufl.tr(eps(a)) * ufl.Identity(2)

    tdim = domain.topology.dim
    fdim = tdim - 1

    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})
    ds = ufl.Measure(
        "ds",
        domain=domain,
        subdomain_data=facet_tags,
        metadata={"quadrature_degree": 4},
    )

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

    # Bottom is fixed in both directions. Left and right are mechanically free.
    bc_bottom_x = fem.dirichletbc(
        zero_x,
        fem.locate_dofs_topological((W.sub(0).sub(0), Vx), fdim, bottom_facets),
        W.sub(0).sub(0),
    )
    bc_bottom_y = fem.dirichletbc(
        zero_y,
        fem.locate_dofs_topological((W.sub(0).sub(1), Vy), fdim, bottom_facets),
        W.sub(0).sub(1),
    )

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

    # Drainage only from the top. Bottom, left, and right no-flow are natural.
    bc_top_p = fem.dirichletbc(
        zero_p,
        fem.locate_dofs_topological((W.sub(1), Qp), fdim, top_facets),
        W.sub(1),
    )

    bcs = [bc_bottom_x, bc_bottom_y, bc_top_p]
    if USE_SIDE_ROLLERS_FOR_PAPER_PROFILE:
        bcs.extend([bc_left_x, bc_right_x])

    traction_factor = 1.0

    checker_source = fem.Constant(domain, PETSc.ScalarType(0.0))
    if case_name.startswith("Q4P4") and TRIGGER_Q4P4_CHECKERBOARD_SOURCE:
        DG0e = basix.ufl.element("DG", domain.basix_cell(), 0)
        DG0 = fem.functionspace(domain, DG0e)
        checker_source = fem.Function(DG0)

        checker_coords = DG0.tabulate_dof_coordinates()[:, :2]
        dx_cell = L_domain / n_side
        dy_cell = H_domain / n_side

        ix = np.floor(checker_coords[:, 0] / dx_cell).astype(int)
        iy = np.floor(checker_coords[:, 1] / dy_cell).astype(int)
        ix = np.clip(ix, 0, n_side - 1)
        iy = np.clip(iy, 0, n_side - 1)

        checker_pattern = np.where((ix + iy) % 2 == 0, 1.0, -1.0)
        source_scale = (
            Q4P4_CHECKERBOARD_SOURCE_AMPLITUDE
            * abs(traction_value[1])
            / E
            / dt
        )

        checker_source.x.array[:] = source_scale * checker_pattern
        checker_source.x.scatter_forward()

    F = (
        ufl.inner(eps(v), sigma(u)) * dx
        - ufl.div(v) * alpha * p * dx
        + q * alpha * ufl.div((u - u_old) / dt) * dx
        + k_over_mu * ufl.inner(ufl.grad(q), ufl.grad(p)) * dx
        - q * checker_source * dx
        - load * traction_factor * ufl.inner(v, traction) * ds(TOP_TAG)
    )

    a = ufl.lhs(F)
    L = ufl.rhs(F)

    problem = fem_petsc.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=w,
        petsc_options_prefix=f"{case_name}_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )

    ux_dof = parent_dofs_at_nodes(W.sub(0).sub(0), coords)
    uy_dof = parent_dofs_at_nodes(W.sub(0).sub(1), coords)
    pp_dof = parent_dofs_at_nodes(W.sub(1), coords)

    def nodal_values():
        arr = w.x.array
        u_nodes = np.column_stack([arr[ux_dof], arr[uy_dof]])
        p_nodes = arr[pp_dof].copy()
        return u_nodes, p_nodes

    fixed_dofs = np.unique(np.concatenate([bc.dof_indices()[0] for bc in bcs]))

    Vu_norm, Vu_norm_to_W = W.sub(0).collapse()
    Qp_norm, Qp_norm_to_W = W.sub(1).collapse()

    # XDMF output uses degree-1 visualization fields, so Q2 displacement can be written.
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

    t_grid = np.linspace(t0, t1, num_steps + 1)
    time_hist = [t0]
    d_norm_hist = [0.0]
    p_norm_hist = [0.0]
    profile_data = None

    xdmf_name = f"terzaghi_oedometer_{case_name}_results.xdmf"
    with XDMFFile(MPI.COMM_WORLD, xdmf_name, "w") as xdmf:
        xdmf.write_mesh(domain)

        update_output_functions()
        xdmf.write_function(u_out, t0)
        xdmf.write_function(p_out, t0)

        for step in range(num_steps):
            t = t0 + (step + 1) * dt

            problem.solve()
            w.x.scatter_forward()

            u_nodes, p_nodes = nodal_values()

            time_hist.append(t)
            d_norm_hist.append(np.linalg.norm(w.x.array[Vu_norm_to_W]))
            p_norm_hist.append(np.linalg.norm(w.x.array[Qp_norm_to_W]))

            if step + 1 == profile_step:
                Qp_profile, Qp_profile_to_W = W.sub(1).collapse()
                p_coords = Qp_profile.tabulate_dof_coordinates()[:, :2]
                p_values = w.x.array[Qp_profile_to_W].copy()

                x_values = np.unique(np.round(p_coords[:, 0], decimals=12))
                profiles = []

                for x_fraction in PROFILE_X_FRACTIONS:
                    x_target = x_fraction * L_domain
                    x_slice = x_values[np.argmin(np.abs(x_values - x_target))]
                    slice_dofs = np.where(np.isclose(p_coords[:, 0], x_slice))[0]
                    order = np.argsort(H_domain - p_coords[slice_dofs, 1])

                    p_slice = p_values[slice_dofs][order]
                    y_slice = p_coords[slice_dofs, 1][order]

                    profiles.append({
                        "x_fraction": x_fraction,
                        "x_slice": x_slice,
                        "z_over_h": (H_domain - y_slice) / H_domain,
                        "p_over_w": p_slice / abs(traction_value[1]),
                    })

                profile_data = {
                    "time": t,
                    "profiles": profiles,
                    "z_over_h": profiles[len(profiles) // 2]["z_over_h"],
                    "p_over_w": profiles[len(profiles) // 2]["p_over_w"],
                    "x_slice": profiles[len(profiles) // 2]["x_slice"],
                }

            update_output_functions()
            xdmf.write_function(u_out, t)
            xdmf.write_function(p_out, t)

            if step != num_steps - 1:
                w_old.x.array[:] = w.x.array
                w_old.x.scatter_forward()

    u_nodes, p_nodes = nodal_values()

    dt_last = t_grid[-1] - t_grid[-2]
    R_vec = fem_petsc.assemble_vector(fem.form(ufl.action(a, w) - L))
    R_vec.assemble()
    R = R_vec.array.copy()
    free_dofs = np.setdiff1d(np.arange(len(R)), fixed_dofs)

    if MPI.COMM_WORLD.rank == 0:
        print(f"\n************************************ {case_name} ************************************")
        print(f"u degree = {u_degree}, p degree = 1")
        print(f"Nel = {Nel}, geometry nodes = {Nnode}, elements per side = {n_side}")
        if case_name.startswith("Q4P4") and TRIGGER_Q4P4_CHECKERBOARD_SOURCE:
            print(
                "Q4P4 checkerboard source amplitude = "
                f"{Q4P4_CHECKERBOARD_SOURCE_AMPLITUDE:.6e}"
            )
        print(f"profile time = {profile_data['time']:.6e} s at x = {profile_data['x_slice']:.6e} m")
        for profile in profile_data["profiles"]:
            print(
                "profile p/w range at "
                f"x/L = {profile['x_fraction']:.2f}: "
                f"[{np.min(profile['p_over_w']):.6e}, {np.max(profile['p_over_w']):.6e}]"
            )
        print(f"final pressure range = [{np.min(p_nodes):.6e}, {np.max(p_nodes):.6e}]")

        print("\nMaximum residual on free DOFs:")
        print(np.max(np.abs(R[free_dofs])))

        print("\nReaction/residual on constrained DOFs:")
        print(R[fixed_dofs])

        print("\nTime history:")
        print(" t        ||d||          ||p||")
        print("--------------------------------")
        for t, dn, pn in zip(time_hist, d_norm_hist, p_norm_hist):
            print(f"{t:5.2f}   {dn:12.5e}   {pn:12.5e}")

    return {
        "case_name": case_name,
        "u_degree": u_degree,
        "W": W,
        "u_nodes": u_nodes,
        "p_nodes": p_nodes,
        "profile_data": profile_data,
    }


n_side = int(np.sqrt(Nel))
if n_side * n_side != Nel:
    raise ValueError("Nel must be a perfect square: 1, 4, 9, 16, ...")

mesh_file = create_geometry(L_domain, H_domain, n_side, n_side)
domain, cell_tags, facet_tags = build_dolfinx_mesh_from_msh(mesh_file)
coords = domain.geometry.x[:, :2].copy()


# ---------------- Solve both interpolation choices ----------------
case_q4p4 = solve_oedometer_case(domain, facet_tags, u_degree=1, case_name="Q4P4_Q1Q1")
case_q9p4 = solve_oedometer_case(domain, facet_tags, u_degree=2, case_name="Q9P4_Q2Q1")


# ---------------- Plot z/h versus p/w at t = 0+ ----------------
if MPI.COMM_WORLD.rank == 0:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    cases = [
        (case_q4p4, "(a) Q4P4: Q1-Q1"),
        (case_q9p4, "(b) Q9P4: Q2-Q1"),
    ]

    for ax, (case, title) in zip(axes, cases):
        profile = case["profile_data"]
        if case["case_name"].startswith("Q4P4"):
            for column_profile in profile["profiles"]:
                ax.plot(
                    column_profile["p_over_w"],
                    column_profile["z_over_h"],
                    linewidth=1.0,
                    label=f"x/L = {column_profile['x_fraction']:.2f}",
                )
        else:
            ax.plot(profile["p_over_w"], profile["z_over_h"], "k-", linewidth=1.5)
        ax.axvline(1.0, color="0.5", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("p / w")
        all_x = np.concatenate([
            column_profile["p_over_w"] for column_profile in profile["profiles"]
        ])
        if np.all(np.isfinite(all_x)):
            xmin = min(-0.2, np.min(all_x) - 0.1 * max(1.0, np.ptp(all_x)))
            xmax = max(2.2, np.max(all_x) + 0.1 * max(1.0, np.ptp(all_x)))
            ax.set_xlim(xmin, xmax)
        else:
            ax.set_xlim(-0.2, 2.2)
        ax.set_ylim(0.0, 1.0)
        ax.invert_yaxis()
        ax.grid(True, linewidth=0.4, alpha=0.5)
        if case["case_name"].startswith("Q4P4"):
            ax.legend(fontsize=8, loc="best")

    axes[0].set_ylabel("z / h")
    fig.suptitle(
        f"Terzaghi pressure profile at t = {case_q4p4['profile_data']['time']:.3e} s"
    )
    plt.tight_layout()
    plt.savefig("gmsh_fenicsx_terzaghi_pressure_profile_q4p4_q9p4.png", dpi=200)

    # ---------------- Final deformed mesh and pressure plots for the stable case ----------------
    domain.topology.create_connectivity(domain.topology.dim, 0)
    dofmap = domain.geometry.dofmap
    num_cells = domain.topology.index_map(domain.topology.dim).size_local

    u_nodes = case_q9p4["u_nodes"]
    p_nodes = case_q9p4["p_nodes"]

    plt.figure(figsize=(7, 4))
    for c in range(num_cells):
        elem = ordered_cell_indices(dofmap[c], coords)
        xy0 = coords[elem]
        xy1 = coords[elem] + scale * u_nodes[elem]

        plt.plot(
            np.r_[xy0[:, 0], xy0[0, 0]],
            np.r_[xy0[:, 1], xy0[0, 1]],
            "k-",
            lw=0.6,
        )
        plt.plot(
            np.r_[xy1[:, 0], xy1[0, 0]],
            np.r_[xy1[:, 1], xy1[0, 1]],
            "r-",
            lw=1.0,
        )

    plt.plot([], [], "k-", label="Original")
    plt.plot([], [], "r-", label="Deformed")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Q9P4: Original and Deformed Mesh")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("gmsh_fenicsx_terzaghi_q9p4_deformed_mesh.png", dpi=200)

    triangles = []
    for c in range(num_cells):
        elem = ordered_cell_indices(dofmap[c], coords)
        triangles.append([elem[0], elem[1], elem[2]])
        triangles.append([elem[0], elem[2], elem[3]])

    triangulation = mtri.Triangulation(
        coords[:, 0],
        coords[:, 1],
        np.array(triangles, dtype=np.int32),
    )

    plt.figure(figsize=(7, 4))
    contour = plt.tricontourf(
        triangulation,
        p_nodes,
        levels=30,
        cmap="jet",
    )

    for c in range(num_cells):
        elem = ordered_cell_indices(dofmap[c], coords)
        xy0 = coords[elem]
        plt.plot(
            np.r_[xy0[:, 0], xy0[0, 0]],
            np.r_[xy0[:, 1], xy0[0, 1]],
            "k-",
            lw=0.4,
        )

    plt.colorbar(contour, label="Pore Pressure")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Q9P4: Final Pore Pressure Distribution")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig("gmsh_fenicsx_terzaghi_q9p4_pressure.png", dpi=200)

    plt.show()
