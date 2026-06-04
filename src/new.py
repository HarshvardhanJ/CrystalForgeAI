import numpy as np
import pyvista as pv

class BravaisLattice:
    """Base class for Bravais lattice generation"""
    
    @staticmethod
    def simple_cubic(a, n_cells):
        """Generate simple cubic lattice points"""
        points = []
        for i in range(n_cells + 1):
            for j in range(n_cells + 1):
                for k in range(n_cells + 1):
                    points.append(np.array([i, j, k]) * a)
        return np.array(points)
    
    @staticmethod
    def body_centered_cubic(a, n_cells):
        """Generate BCC lattice points"""
        lattice_points = []
        for i in range(n_cells):
            for j in range(n_cells):
                for k in range(n_cells):
                    lattice_points.append(np.array([i, j, k]))
        lattice_points = np.array(lattice_points)
        return lattice_points * a
    
    @staticmethod
    def face_centered_cubic(a, n_cells):
        """Generate FCC lattice points"""
        lattice_points = []
        for i in range(n_cells):
            for j in range(n_cells):
                for k in range(n_cells):
                    lattice_points.append(np.array([i, j, k]))
        lattice_points = np.array(lattice_points)
        return lattice_points * a
    
    @staticmethod
    def simple_tetragonal(a, c, n_cells):
        """Generate simple tetragonal lattice points"""
        points = []
        for i in range(n_cells):
            for j in range(n_cells):
                for k in range(n_cells):
                    points.append(np.array([i * a, j * a, k * c]))
        return np.array(points)
    
    @staticmethod
    def body_centered_tetragonal(a, c, n_cells):
        """Generate body-centered tetragonal lattice points"""
        lattice_points = []
        for i in range(n_cells):
            for j in range(n_cells):
                for k in range(n_cells):
                    lattice_points.append(np.array([i * a, j * a, k * c]))
        return np.array(lattice_points)

class CrystalStructure:
    """Defines crystal structures with Bravais lattice + basis"""
    
    STRUCTURES = {
        'sc': {
            'name': 'Simple Cubic',
            'lattice': 'simple_cubic',
            'basis': np.array([[0, 0, 0]]),
            'color': 'green',
            'coordination': 6,
            'packing_efficiency': 0.52,
            'bond_cutoff': 1.01
        },
        'bcc': {
            'name': 'Body-Centered Cubic',
            'lattice': 'body_centered_cubic',
            'basis': np.array([[0, 0, 0], [0.5, 0.5, 0.5]]),
            'color': 'blue',
            'coordination': 8,
            'packing_efficiency': 0.68,
            'bond_cutoff': 0.87
        },
        'fcc': {
            'name': 'Face-Centered Cubic',
            'lattice': 'face_centered_cubic',
            'basis': np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]),
            'color': 'red',
            'coordination': 12,
            'packing_efficiency': 0.74,
            'bond_cutoff': 0.71
        },
        'diamond': {
            'name': 'Diamond Structure',
            'lattice': 'face_centered_cubic',
            'basis': np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0.5, 0], [0.75, 0.75, 0.25],
                              [0.5, 0, 0.5], [0.75, 0.25, 0.75], [0, 0.5, 0.5], [0.25, 0.75, 0.75]]),
            'color': 'yellow',
            'coordination': 4,
            'packing_efficiency': 0.34,
            'bond_cutoff': 0.44
        },
        'simple_tetragonal': {
            'name': 'Simple Tetragonal',
            'lattice': 'simple_tetragonal',
            'basis': np.array([[0, 0, 0]]),
            'color': 'cyan',
            'coordination': 6,
            'packing_efficiency': 0.52,
            'bond_cutoff': 1.01
        },
        'bct': {
            'name': 'Body-Centered Tetragonal',
            'lattice': 'body_centered_tetragonal',
            'basis': np.array([[0, 0, 0], [0.5, 0.5, 0.5]]),
            'color': 'magenta',
            'coordination': 8,
            'packing_efficiency': 0.68,
            'bond_cutoff': 0.87
        }
    }

def generate_crystal_structure(structure_type, a, n_cells, c=None):
    """
    Generate crystal structure using proper crystallographic approach
    """
    if structure_type not in CrystalStructure.STRUCTURES:
        raise ValueError(f"Unknown structure type: {structure_type}")
    
    structure_info = CrystalStructure.STRUCTURES[structure_type]
    basis = structure_info['basis']
    
    all_points = []
    
    # For structures that need boundary atoms (BCC, FCC, etc.)
    if structure_type in ['bcc', 'fcc', 'bct']:
        for i in range(n_cells + 1):
            for j in range(n_cells + 1):
                for k in range(n_cells + 1):
                    cell_origin = np.array([i, j, k])
                    for basis_vector in basis:
                        if c is not None and 'tetragonal' in structure_info['lattice']:
                            point = np.array([
                                (cell_origin[0] + basis_vector[0]) * a,
                                (cell_origin[1] + basis_vector[1]) * a,
                                (cell_origin[2] + basis_vector[2]) * c
                            ])
                        else:
                            point = (cell_origin + basis_vector) * a
                        
                        # Only keep points within bounds
                        if c is not None:
                            max_bound = max(n_cells * a, n_cells * c)
                        else:
                            max_bound = n_cells * a
                        
                        if np.all(point <= max_bound + 1e-10):
                            all_points.append(point)
    
    # For structures with complete basis (diamond, SC)
    else:
        for i in range(n_cells):
            for j in range(n_cells):
                for k in range(n_cells):
                    cell_origin = np.array([i, j, k])
                    for basis_vector in basis:
                        if c is not None and 'tetragonal' in structure_info['lattice']:
                            point = np.array([
                                (cell_origin[0] + basis_vector[0]) * a,
                                (cell_origin[1] + basis_vector[1]) * a,
                                (cell_origin[2] + basis_vector[2]) * c
                            ])
                        else:
                            point = (cell_origin + basis_vector) * a
                        
                        all_points.append(point)
    
    points = np.array(all_points)
    # Remove duplicates that might occur at boundaries
    points = np.unique(np.round(points, decimals=10), axis=0)
    return points

def calculate_bonds(points, structure_type, a):
    """Calculate bonds between atoms"""
    if structure_type not in CrystalStructure.STRUCTURES:
        cutoff = a * 1.1
    else:
        cutoff = a * CrystalStructure.STRUCTURES[structure_type]['bond_cutoff']
    
    bonds = []
    for i, p1 in enumerate(points):
        for j, p2 in enumerate(points):
            if i < j:
                distance = np.linalg.norm(p1 - p2)
                if distance < cutoff and distance > 0.01:
                    bonds.append([i, j])
    
    return np.array(bonds)

def visualize_structure(structure_type, a=1, n_cells=2, c=None, show_unit_cells=False, show_bonds=False):
    """Visualize crystal structure"""
    
    if structure_type not in CrystalStructure.STRUCTURES:
        print(f"Invalid structure type. Choose from: {list(CrystalStructure.STRUCTURES.keys())}")
        return
    
    structure_info = CrystalStructure.STRUCTURES[structure_type]
    points = generate_crystal_structure(structure_type, a, n_cells, c)
    
    plotter = pv.Plotter()
    
    sphere_radius = a * 0.1
    for point in points:
        sphere = pv.Sphere(radius=sphere_radius, center=point)
        plotter.add_mesh(sphere, color=structure_info['color'], smooth_shading=True)
    
    info_text = f"{structure_info['name']}\n"
    info_text += f"Bravais Lattice: {structure_info['lattice'].replace('_', ' ').title()}\n"
    info_text += f"Basis Atoms: {len(structure_info['basis'])}\n"
    info_text += f"Lattice Parameter a: {a:.2f}\n"
    if c is not None and 'tetragonal' in structure_info['lattice']:
        info_text += f"Lattice Parameter c: {c:.2f}\n"
    info_text += f"Unit Cells: {n_cells}³\n"
    info_text += f"Total Atoms: {len(points)}\n"
    info_text += f"Coordination: {structure_info['coordination']}\n"
    info_text += f"Packing Efficiency: {structure_info['packing_efficiency']:.2f}"
    
    plotter.add_text(info_text, position='upper_right', font_size=9, color='black')
    
    if show_bonds:
        bonds = calculate_bonds(points, structure_type, a)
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

def compare_structures(structure_types, a=1, n_cells=2):
    """Compare two crystal structures side by side"""
    if len(structure_types) != 2:
        print("Please provide exactly 2 structure types for comparison")
        return
    
    plotter = pv.Plotter(shape=(1, 2))
    
    for idx, structure_type in enumerate(structure_types):
        if structure_type not in CrystalStructure.STRUCTURES:
            continue
        
        structure_info = CrystalStructure.STRUCTURES[structure_type]
        points = generate_crystal_structure(structure_type, a, n_cells)
        
        plotter.subplot(0, idx)
        
        sphere_radius = a * 0.1
        for point in points:
            sphere = pv.Sphere(radius=sphere_radius, center=point)
            plotter.add_mesh(sphere, color=structure_info['color'], smooth_shading=True)
        
        bounds = [0, n_cells * a, 0, n_cells * a, 0, n_cells * a]
        box = pv.Box(bounds=bounds)
        plotter.add_mesh(box, style="wireframe", color="black", line_width=2)
        
        info_text = f"{structure_info['name']}\nAtoms: {len(points)}"
        plotter.add_text(info_text, position='upper_left', font_size=10)
        plotter.add_axes()
        plotter.camera_position = 'iso'
    
    plotter.show()

def get_user_input():
    """Get user input for visualization parameters"""
    print("=== Crystal Structure Visualizer (Bravais Lattice + Basis) ===")
    print("\nAvailable structures:")
    structure_list = list(CrystalStructure.STRUCTURES.keys())
    for idx, struct in enumerate(structure_list, 1):
        struct_info = CrystalStructure.STRUCTURES[struct]
        print(f"  {idx}. {struct} - {struct_info['name']}")
    
    while True:
        choice = input(f"\nEnter structure number (1-{len(structure_list)}): ").strip()
        try:
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(structure_list):
                structure_type = structure_list[choice_idx]
                break
            print(f"Invalid number. Please enter 1-{len(structure_list)}")
        except ValueError:
            print("Please enter a valid number.")
    
    while True:
        try:
            a = float(input("Enter lattice parameter a (default=1): ") or "1")
            if a > 0:
                break
            print("Lattice parameter must be positive.")
        except ValueError:
            print("Please enter a valid number.")
    
    c = None
    if 'tetragonal' in CrystalStructure.STRUCTURES[structure_type]['lattice']:
        while True:
            try:
                c_input = input(f"Enter lattice parameter c (default={a*1.5:.2f}): ")
                if c_input:
                    c = float(c_input)
                    if c > 0:
                        break
                    print("Lattice parameter must be positive.")
                else:
                    c = a * 1.5
                    break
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
    
    return structure_type, a, c, n_cells, show_unit_cells, show_bonds

def main():
    """Main program loop"""
    while True:
        print("\n=== Main Menu ===")
        print("1. Single structure visualization")
        print("2. Compare two structures")
        print("3. List all available structures")
        print("4. Exit")
        
        choice = input("Choose option (1/2/3/4): ").strip()
        
        if choice == '1':
            structure_type, a, c, n_cells, show_unit_cells, show_bonds = get_user_input()
            
            print(f"\nGenerating {structure_type.upper()} structure:")
            print(f"  Lattice parameter a: {a}")
            if c is not None:
                print(f"  Lattice parameter c: {c}")
            print(f"  Number of cells: {n_cells}")
            print(f"  Show unit cells: {show_unit_cells}")
            print(f"  Show bonds: {show_bonds}")
            
            visualize_structure(structure_type, a, n_cells, c, show_unit_cells, show_bonds)
        
        elif choice == '2':
            print("Select two structure types for comparison:")
            structure1 = input(f"First structure ({', '.join(CrystalStructure.STRUCTURES.keys())}): ").strip().lower()
            structure2 = input(f"Second structure ({', '.join(CrystalStructure.STRUCTURES.keys())}): ").strip().lower()
            
            try:
                a = float(input("Enter lattice parameter (default=1): ") or "1")
                n_cells = int(input("Enter number of unit cells (default=2): ") or "2")
            except ValueError:
                print("Invalid input, using defaults")
                a, n_cells = 1, 2
            
            compare_structures([structure1, structure2], a, n_cells)
        
        elif choice == '3':
            print("\n=== Available Crystal Structures ===")
            for key, info in CrystalStructure.STRUCTURES.items():
                print(f"\n{key}:")
                print(f"  Name: {info['name']}")
                print(f"  Bravais Lattice: {info['lattice'].replace('_', ' ').title()}")
                print(f"  Basis atoms: {len(info['basis'])}")
                print(f"  Coordination: {info['coordination']}")
                print(f"  Packing efficiency: {info['packing_efficiency']}")
        
        elif choice == '4':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
