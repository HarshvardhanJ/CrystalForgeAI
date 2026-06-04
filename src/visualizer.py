import numpy as np
import pyvista as pv

def gen_fcc(a=1, n_cells=1):
    """Generate FCC lattice with correct basis vectors"""
    basis = np.array([
        [0, 0, 0],
        [0.5, 0.5, 0],
        [0.5, 0, 0.5],
        [0, 0.5, 0.5]
    ])
    
    points = []
    for i in range(n_cells + 1):
        for j in range(n_cells + 1):
            for k in range(n_cells + 1):
                cell_origin = np.array([i, j, k])
                for b in basis:
                    point = (cell_origin + b) * a
                    if np.all(point <= n_cells * a + 1e-10):
                        points.append(point)
    
    points = np.array(points)
    points = np.unique(np.round(points, decimals=10), axis=0)
    return points

def gen_bcc(a=1, n_cells=1):
    """Generate BCC lattice with correct basis vectors"""
    basis = np.array([
        [0, 0, 0],
        [0.5, 0.5, 0.5],
    ])
    
    points = []
    for i in range(n_cells + 1):
        for j in range(n_cells + 1):
            for k in range(n_cells + 1):
                cell_origin = np.array([i, j, k])
                for b in basis:
                    point = (cell_origin + b) * a
                    if np.all(point <= n_cells * a + 1e-10):
                        points.append(point)
    
    points = np.array(points)
    points = np.unique(np.round(points, decimals=10), axis=0)
    return points

def gen_sc(a=1, n_cells=1):
    """Generate Simple Cubic lattice"""
    points = []
    for i in range(n_cells + 1):
        for j in range(n_cells + 1):
            for k in range(n_cells + 1):
                points.append(np.array([i, j, k]) * a)
    
    return np.array(points)

def gen_diamond(a=1, n_cells=1):
    """Generate Diamond structure with correct basis vectors"""
    basis = np.array([
        [0, 0, 0],
        [0.25, 0.25, 0.25],
        [0.5, 0.5, 0],
        [0.75, 0.75, 0.25],
        [0.5, 0, 0.5],
        [0.75, 0.25, 0.75],
        [0, 0.5, 0.5],
        [0.25, 0.75, 0.75]
    ])
    
    points = []
    for i in range(n_cells):
        for j in range(n_cells):
            for k in range(n_cells):
                cell_origin = np.array([i, j, k])
                for b in basis:
                    point = (cell_origin + b) * a
                    points.append(point)
    
    for i in range(n_cells + 1):
        for j in range(n_cells + 1):
            points.append(np.array([i * 0.5, j * 0.5, 0]) * a * 2)
            points.append(np.array([i * 0.5, j * 0.5, n_cells]) * a * 2)
            points.append(np.array([i * 0.5, 0, j * 0.5]) * a * 2)
            points.append(np.array([i * 0.5, n_cells, j * 0.5]) * a * 2)
            points.append(np.array([0, i * 0.5, j * 0.5]) * a * 2)
            points.append(np.array([n_cells, i * 0.5, j * 0.5]) * a * 2)
    
    points = np.array(points)
    points = points[np.all(points <= n_cells * a + 1e-10, axis=1)]
    points = np.unique(np.round(points, decimals=10), axis=0)
    return points

def calculate_bonds(points, lattice_type, a):
    """Calculate bonds with correct cutoff distances"""
    bonds = []
    
    if lattice_type.lower() == 'fcc':
        cutoff = a * 0.71
    elif lattice_type.lower() == 'bcc':
        cutoff = a * 0.87
    elif lattice_type.lower() == 'sc':
        cutoff = a * 1.01
    elif lattice_type.lower() == 'diamond':
        cutoff = a * 0.44
    else:
        cutoff = a * 1.1
    
    for i, p1 in enumerate(points):
        for j, p2 in enumerate(points):
            if i < j:
                distance = np.linalg.norm(p1 - p2)
                if distance < cutoff and distance > 0.01:  
                    bonds.append([i, j])
    
    return np.array(bonds)

def get_lattice_info(lattice_type):
    """Get lattice information with correct coordination numbers"""
    info = {
        'fcc': {'color': 'red', 'name': 'Face-Centered Cubic', 'coordination': 12},
        'bcc': {'color': 'blue', 'name': 'Body-Centered Cubic', 'coordination': 8},
        'sc': {'color': 'green', 'name': 'Simple Cubic', 'coordination': 6},
        'diamond': {'color': 'yellow', 'name': 'Diamond Structure', 'coordination': 4}
    }
    return info.get(lattice_type.lower(), {'color': 'gray', 'name': 'Unknown', 'coordination': 0})

def calculate_structure_properties(points, lattice_type, a, n_cells):
    """Calculate structure properties with correct values"""
    total_volume = (a * n_cells) ** 3
    
    if lattice_type.lower() == 'fcc':
        packing_efficiency = 0.74
        atoms_per_cell = 4
        expected_atoms = 4 * n_cells**3 + 6 * n_cells**2 + 3 * n_cells + 1
    elif lattice_type.lower() == 'bcc':
        packing_efficiency = 0.68
        atoms_per_cell = 2
        expected_atoms = 2 * n_cells**3 + n_cells**2 + n_cells + 1
    elif lattice_type.lower() == 'sc':
        packing_efficiency = 0.52
        atoms_per_cell = 1
        expected_atoms = (n_cells + 1) ** 3
    elif lattice_type.lower() == 'diamond':
        packing_efficiency = 0.34
        atoms_per_cell = 8
        expected_atoms = 8 * n_cells**3
    else:
        packing_efficiency = 0.0
        atoms_per_cell = 1
        expected_atoms = len(points)
    
    return {
        'packing_efficiency': packing_efficiency,
        'atoms_per_cell': atoms_per_cell,
        'expected_atoms': expected_atoms,
        'actual_atoms': len(points)
    }

def visualize_lattice(lattice_type, a=1, n_cells=2, show_unit_cells=False, show_bonds=False):
    """Visualize lattice structure with correct positioning"""
    lattice_generators = {
        'fcc': gen_fcc,
        'bcc': gen_bcc,
        'sc': gen_sc,
        'diamond': gen_diamond
    }
    
    if lattice_type.lower() not in lattice_generators:
        print(f"Invalid lattice type. Choose from: {list(lattice_generators.keys())}")
        return
    
    points = lattice_generators[lattice_type.lower()](a, n_cells)
    lattice_info = get_lattice_info(lattice_type)
    structure_props = calculate_structure_properties(points, lattice_type, a, n_cells)
    
    plotter = pv.Plotter()
    
    sphere_radius = a * 0.1  
    for point in points:
        sphere = pv.Sphere(radius=sphere_radius, center=point)
        plotter.add_mesh(sphere, color=lattice_info['color'], smooth_shading=True)
    
    info_text = f"{lattice_info['name']}\n"
    info_text += f"Lattice Parameter: {a:.2f}\n"
    info_text += f"Unit Cells: {n_cells}³\n"
    info_text += f"Total Atoms: {len(points)}\n"
    info_text += f"Coordination: {lattice_info['coordination']}\n"
    info_text += f"Packing Efficiency: {structure_props['packing_efficiency']:.2f}"
    
    plotter.add_text(info_text, position='upper_right', font_size=10, color='black', font_file='./font/JetBrainsMono-Regular.ttf')
    
    if show_bonds:
        bonds = calculate_bonds(points, lattice_type, a)
        if len(bonds) > 0:
            for bond in bonds:
                line = pv.Line(points[bond[0]], points[bond[1]])
                plotter.add_mesh(line, color='gray', line_width=2, opacity=0.6)
    
    if show_unit_cells:
        for i in range(n_cells):
            for j in range(n_cells):
                for k in range(n_cells):
                    cell_origin = np.array([i, j, k]) * a
                    
                    vertices = np.array([
                        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
                    ]) * a + cell_origin
                    
                    edges = [
                        [0, 1], [1, 2], [2, 3], [3, 0],  
                        [4, 5], [5, 6], [6, 7], [7, 4],  
                        [0, 4], [1, 5], [2, 6], [3, 7]   
                    ]
                    
                    for edge in edges:
                        line = pv.Line(vertices[edge[0]], vertices[edge[1]])
                        plotter.add_mesh(line, color='green', line_width=1, opacity=0.5)
    
    bounds = [0, n_cells * a, 0, n_cells * a, 0, n_cells * a]
    box = pv.Box(bounds=bounds)
    plotter.add_mesh(box, style="wireframe", color="black", line_width=3)
    
    plotter.add_axes()
    
    plotter.camera_position = 'iso'
    plotter.show()

def compare_structures(lattice_types, a=1, n_cells=2):
    """Compare two lattice structures side by side"""
    if len(lattice_types) != 2:
        print("Please provide exactly 2 lattice types for comparison")
        return
    
    plotter = pv.Plotter(shape=(1, 2))
    
    lattice_generators = {
        'fcc': gen_fcc,
        'bcc': gen_bcc,
        'sc': gen_sc,
        'diamond': gen_diamond
    }
    
    for idx, lattice_type in enumerate(lattice_types):
        if lattice_type.lower() not in lattice_generators:
            continue
            
        points = lattice_generators[lattice_type.lower()](a, n_cells)
        lattice_info = get_lattice_info(lattice_type)
        structure_props = calculate_structure_properties(points, lattice_type, a, n_cells)
        
        plotter.subplot(0, idx)
        
        sphere_radius = a * 0.1
        for point in points:
            sphere = pv.Sphere(radius=sphere_radius, center=point)
            plotter.add_mesh(sphere, color=lattice_info['color'], smooth_shading=True)
        
        bounds = [0, n_cells * a, 0, n_cells * a, 0, n_cells * a]
        box = pv.Box(bounds=bounds)
        plotter.add_mesh(box, style="wireframe", color="black", line_width=2)
        
        info_text = f"{lattice_info['name']}\nAtoms: {len(points)}"
        plotter.add_text(info_text, position='upper_left', font_size=10)
        plotter.add_axes()
        plotter.camera_position = 'iso'
    
    plotter.show()

def get_user_input():
    """Get user input for visualization parameters"""
    print("=== Enhanced Lattice Structure Visualizer ===")
    print("Available lattice types: FCC, BCC, SC (Simple Cubic), Diamond")
    
    while True:
        lattice_type = input("Enter lattice type (fcc/bcc/sc/diamond): ").strip().lower()
        if lattice_type in ['fcc', 'bcc', 'sc', 'diamond']:
            break
        print("Invalid input. Please enter 'fcc', 'bcc', 'sc', or 'diamond'.")
    
    while True:
        try:
            a = float(input("Enter lattice parameter (default=1): ") or "1")
            if a > 0:
                break
            print("Lattice parameter must be positive.")
        except ValueError:
            print("Please enter a valid number.")
    
    while True:
        try:
            n_cells = int(input("Enter number of unit cells (default=2): ") or "2")
            if n_cells > 0:
                break
            print("Number of cells must be positive.")
        except ValueError:
            print("Please enter a valid integer.")
    
    while True:
        show_unit_cells_input = input("Show unit cell outlines? (y/n, default=n): ").strip().lower()
        if show_unit_cells_input in ['', 'n', 'no']:
            show_unit_cells = False
            break
        elif show_unit_cells_input in ['y', 'yes']:
            show_unit_cells = True
            break
        print("Please enter 'y' for yes or 'n' for no.")
    
    while True:
        show_bonds_input = input("Show atomic bonds? (y/n, default=n): ").strip().lower()
        if show_bonds_input in ['', 'n', 'no']:
            show_bonds = False
            break
        elif show_bonds_input in ['y', 'yes']:
            show_bonds = True
            break
        print("Please enter 'y' for yes or 'n' for no.")
    
    return lattice_type, a, n_cells, show_unit_cells, show_bonds

def main():
    """Main program loop"""
    while True:
        print("\n=== Main Menu ===")
        print("1. Single structure visualization")
        print("2. Compare two structures")
        print("3. Exit")
        
        choice = input("Choose option (1/2/3): ").strip()
        
        if choice == '1':
            lattice_type, a, n_cells, show_unit_cells, show_bonds = get_user_input()
            
            print(f"\nGenerating {lattice_type.upper()} lattice:")
            print(f"  Lattice parameter: {a}")
            print(f"  Number of cells: {n_cells}")
            print(f"  Show unit cells: {show_unit_cells}")
            print(f"  Show bonds: {show_bonds}")
            
            visualize_lattice(lattice_type, a, n_cells, show_unit_cells, show_bonds)
        
        elif choice == '2':
            print("Select two lattice types for comparison:")
            lattice1 = input("First lattice (fcc/bcc/sc/diamond): ").strip().lower()
            lattice2 = input("Second lattice (fcc/bcc/sc/diamond): ").strip().lower()
            
            try:
                a = float(input("Enter lattice parameter (default=1): ") or "1")
                n_cells = int(input("Enter number of unit cells (default=2): ") or "2")
            except ValueError:
                print("Invalid input, using defaults")
                a, n_cells = 1, 2
            
            compare_structures([lattice1, lattice2], a, n_cells)
        
        elif choice == '3':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
