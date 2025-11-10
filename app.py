import streamlit as st
import numpy as np
import pyvista as pv
from stpyvista import stpyvista
import json
import pandas as pd
import torch
from torch_geometric.data import Batch
import time
from pathlib import Path
from models.dataset import CrystalGraphDataset, get_feature_dims
from models.model import CrystalGNN

st.set_page_config(
    page_title="CrystalForge AI",
    page_icon="⬡",
    layout="wide"
)

def get_element_color(element):
    colors = {
        'H': [1.0, 1.0, 1.0], 'He': [0.85, 1.0, 1.0],
        'Li': [0.8, 0.5, 1.0], 'Be': [0.76, 1.0, 0.0], 'B': [1.0, 0.71, 0.71],
        'C': [0.2, 0.2, 0.2], 'N': [0.05, 0.05, 0.7], 'O': [1.0, 0.05, 0.05],
        'F': [0.56, 0.88, 0.31], 'Ne': [0.7, 0.89, 0.96],
        'Na': [0.67, 0.36, 0.95], 'Mg': [0.54, 1.0, 0.0], 'Al': [0.75, 0.65, 0.65],
        'Si': [0.24, 0.24, 0.68], 'P': [1.0, 0.5, 0.0], 'S': [1.0, 1.0, 0.19],
        'Cl': [0.12, 0.94, 0.12], 'Ar': [0.5, 0.82, 0.89],
        'K': [0.56, 0.25, 0.83], 'Ca': [0.24, 1.0, 0.0], 'Sc': [0.9, 0.9, 0.9],
        'Ti': [0.75, 0.76, 0.78], 'V': [0.65, 0.65, 0.67], 'Cr': [0.54, 0.6, 0.78],
        'Mn': [0.61, 0.48, 0.78], 'Fe': [0.88, 0.4, 0.2], 'Co': [0.24, 0.57, 0.68],
        'Ni': [0.31, 0.82, 0.31], 'Cu': [0.78, 0.5, 0.2], 'Zn': [0.49, 0.5, 0.69],
        'Ga': [0.76, 0.56, 0.56], 'Ge': [0.4, 0.56, 0.56], 'As': [0.74, 0.5, 0.89],
        'Se': [1.0, 0.63, 0.0], 'Br': [0.65, 0.16, 0.16], 'Kr': [0.36, 0.72, 0.82],
        'Rb': [0.44, 0.18, 0.69], 'Sr': [0.0, 1.0, 0.0], 'Y': [0.58, 1.0, 1.0],
        'Zr': [0.58, 0.88, 0.88], 'Nb': [0.45, 0.76, 0.79], 'Mo': [0.33, 0.71, 0.71],
        'Tc': [0.23, 0.62, 0.62], 'Ru': [0.14, 0.56, 0.56], 'Rh': [0.04, 0.49, 0.55],
        'Pd': [0.0, 0.41, 0.52], 'Ag': [0.75, 0.75, 0.75], 'Cd': [1.0, 0.85, 0.56],
        'In': [0.65, 0.46, 0.45], 'Sn': [0.4, 0.5, 0.5], 'Sb': [0.62, 0.39, 0.71],
        'Te': [0.83, 0.48, 0.0], 'I': [0.58, 0.0, 0.58], 'Xe': [0.26, 0.62, 0.69],
        'Cs': [0.34, 0.09, 0.56], 'Ba': [0.0, 0.79, 0.0], 'La': [0.44, 0.83, 1.0],
        'Ce': [1.0, 1.0, 0.78], 'Pr': [0.85, 1.0, 0.78], 'Nd': [0.78, 1.0, 0.78],
        'Pm': [0.64, 1.0, 0.78], 'Sm': [0.56, 1.0, 0.78], 'Eu': [0.38, 1.0, 0.78],
        'Gd': [0.27, 1.0, 0.78], 'Tb': [0.19, 1.0, 0.78], 'Dy': [0.12, 1.0, 0.78],
        'Ho': [0.0, 1.0, 0.61], 'Er': [0.0, 0.9, 0.46], 'Tm': [0.0, 0.83, 0.32],
        'Yb': [0.0, 0.75, 0.22], 'Lu': [0.0, 0.67, 0.14], 'Hf': [0.3, 0.76, 1.0],
        'Ta': [0.3, 0.65, 1.0], 'W': [0.13, 0.58, 0.84], 'Re': [0.15, 0.49, 0.67],
        'Os': [0.15, 0.4, 0.59], 'Ir': [0.09, 0.33, 0.53], 'Pt': [0.82, 0.82, 0.88],
        'Au': [1.0, 0.82, 0.14], 'Hg': [0.72, 0.72, 0.82], 'Tl': [0.65, 0.33, 0.3],
        'Pb': [0.34, 0.35, 0.38], 'Bi': [0.62, 0.31, 0.71], 'Po': [0.67, 0.36, 0.0],
        'At': [0.46, 0.31, 0.27], 'Rn': [0.26, 0.51, 0.59],
        'Fr': [0.26, 0.0, 0.4], 'Ra': [0.0, 0.49, 0.0], 'Ac': [0.44, 0.67, 0.98],
        'Th': [0.0, 0.73, 1.0], 'Pa': [0.0, 0.63, 1.0], 'U': [0.0, 0.56, 1.0],
        'Np': [0.0, 0.5, 1.0], 'Pu': [0.0, 0.42, 1.0], 'Am': [0.33, 0.36, 0.95],
        'Cm': [0.47, 0.36, 0.89], 'Bk': [0.54, 0.31, 0.89], 'Cf': [0.63, 0.21, 0.83],
        'Es': [0.7, 0.12, 0.83], 'Fm': [0.7, 0.12, 0.73], 'Md': [0.7, 0.05, 0.65],
        'No': [0.74, 0.05, 0.53], 'Lr': [0.78, 0.0, 0.4]
    }
    return colors.get(element, [0.5, 0.5, 0.5])

def get_element_radius(element):
    radii = {
        'H': 0.31, 'He': 0.28, 'Li': 1.28, 'Be': 0.96, 'B': 0.84,
        'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57, 'Ne': 0.58,
        'Na': 1.66, 'Mg': 1.41, 'Al': 1.21, 'Si': 1.11, 'P': 1.07,
        'S': 1.05, 'Cl': 1.02, 'Ar': 1.06, 'K': 2.03, 'Ca': 1.76,
        'Sc': 1.70, 'Ti': 1.60, 'V': 1.53, 'Cr': 1.39, 'Mn': 1.39,
        'Fe': 1.32, 'Co': 1.26, 'Ni': 1.24, 'Cu': 1.32, 'Zn': 1.22,
        'Ga': 1.22, 'Ge': 1.20, 'As': 1.19, 'Se': 1.20, 'Br': 1.20,
        'Kr': 1.16, 'Rb': 2.20, 'Sr': 1.95, 'Y': 1.90, 'Zr': 1.75,
        'Nb': 1.64, 'Mo': 1.54, 'Tc': 1.47, 'Ru': 1.46, 'Rh': 1.42,
        'Pd': 1.39, 'Ag': 1.45, 'Cd': 1.44, 'In': 1.42, 'Sn': 1.39,
        'Sb': 1.39, 'Te': 1.38, 'I': 1.39, 'Xe': 1.40, 'Cs': 2.44,
        'Ba': 2.15, 'La': 2.07, 'Ce': 2.04, 'Pr': 2.03, 'Nd': 2.01,
        'Pm': 1.99, 'Sm': 1.98, 'Eu': 1.98, 'Gd': 1.96, 'Tb': 1.94,
        'Dy': 1.92, 'Ho': 1.92, 'Er': 1.89, 'Tm': 1.90, 'Yb': 1.87,
        'Lu': 1.87, 'Hf': 1.75, 'Ta': 1.70, 'W': 1.62, 'Re': 1.51,
        'Os': 1.44, 'Ir': 1.41, 'Pt': 1.36, 'Au': 1.36, 'Hg': 1.32,
        'Tl': 1.45, 'Pb': 1.46, 'Bi': 1.48, 'Po': 1.40, 'At': 1.50,
        'Rn': 1.50, 'Fr': 2.60, 'Ra': 2.21, 'Ac': 2.15, 'Th': 2.06,
        'Pa': 2.00, 'U': 1.96, 'Np': 1.90, 'Pu': 1.87, 'Am': 1.80,
        'Cm': 1.69
    }
    return radii.get(element, 1.0) * 0.5

@st.cache_resource
def load_model(model_path, structures_path, targets_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset = CrystalGraphDataset(
        structures_path, targets_path,
        target_property='energy_per_atom',
        normalize=True
    )
    
    feature_dims = get_feature_dims(dataset)
    model = CrystalGNN(
        node_dim=feature_dims['node_dim'],
        edge_dim=feature_dims['edge_dim'],
        lattice_dim=feature_dims['lattice_dim'],
        hidden_dim=128, num_layers=3
    )
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, dataset, device

@st.cache_data
def load_structures(structures_path, targets_path):
    with open(structures_path, 'r') as f:
        structures = json.load(f)
    
    targets_df = pd.read_csv(targets_path)
    
    return structures, targets_df

def predict_energy(model, dataset, device, structure_idx):
    data = dataset[structure_idx]
    batch = Batch.from_data_list([data]).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        normalized_pred = model(batch).squeeze().item()
    inference_time = (time.time() - start_time) * 1000
    
    predicted_energy = dataset.denormalize_target(normalized_pred)
    true_energy = dataset.denormalize_target(data.y.item())
    
    return {
        'predicted_energy': predicted_energy,
        'true_energy': true_energy,
        'error': abs(predicted_energy - true_energy),
        'inference_time_ms': inference_time,
        'material_id': data.material_id
    }

def create_structure_mesh(structure_data):
    plotter = pv.Plotter()
    plotter.set_background([0.95, 0.95, 0.97])
    
    structure = structure_data['structure']
    lattice = structure_data['lattice']
    
    a = lattice['a']
    b = lattice['b']
    c = lattice['c']
    alpha = np.radians(lattice['alpha'])
    beta = np.radians(lattice['beta'])
    gamma = np.radians(lattice['gamma'])
    
    a_vec = np.array([a, 0, 0])
    b_vec = np.array([b * np.cos(gamma), b * np.sin(gamma), 0])
    
    c_x = c * np.cos(beta)
    c_y = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    c_z = np.sqrt(c**2 - c_x**2 - c_y**2)
    c_vec = np.array([c_x, c_y, c_z])
    
    center = (a_vec + b_vec + c_vec) / 2
    
    vertices = np.array([
        [0, 0, 0], a_vec, b_vec, a_vec + b_vec,
        c_vec, a_vec + c_vec, b_vec + c_vec, a_vec + b_vec + c_vec
    ]) - center
    
    edges = [
        [0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
        [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]
    ]
    
    for edge in edges:
        line = pv.Line(vertices[edge[0]], vertices[edge[1]])
        plotter.add_mesh(line, color='#2c3e50', line_width=1.5, opacity=0.7)
    
    for node in structure['node_features']:
        frac_coords = np.array(node['frac_coords'])
        cart_coords = (frac_coords[0] * a_vec + 
                      frac_coords[1] * b_vec + 
                      frac_coords[2] * c_vec) - center
        
        element = node['element']
        color = get_element_color(element)
        radius = get_element_radius(element)
        
        sphere = pv.Sphere(radius=radius, center=cart_coords, theta_resolution=32, phi_resolution=32)
        plotter.add_mesh(sphere, color=color, smooth_shading=True, specular=0.5, specular_power=15)
    
    if len(structure['edges']) > 0:
        for i, j in structure['edges']:
            node1 = structure['node_features'][i]
            node2 = structure['node_features'][j]
            
            frac1 = np.array(node1['frac_coords'])
            frac2 = np.array(node2['frac_coords'])
            
            cart1 = (frac1[0] * a_vec + frac1[1] * b_vec + frac1[2] * c_vec) - center
            cart2 = (frac2[0] * a_vec + frac2[1] * b_vec + frac2[2] * c_vec) - center
            
            bond = pv.Cylinder(center=(cart1 + cart2)/2, 
                             direction=cart2 - cart1,
                             radius=0.12,
                             height=np.linalg.norm(cart2 - cart1))
            plotter.add_mesh(bond, color='#7f8c8d', opacity=0.6, smooth_shading=True)
    
    plotter.camera_position = [(max(a, b, c) * 2, max(a, b, c) * 2, max(a, b, c) * 2),
                              (0, 0, 0),
                              (0, 0, 1)]
    plotter.camera.zoom(1.3)
    
    return plotter

def main():
    st.markdown("""
        <style>
        .main { background-color: #fafafa; }
        [data-testid="stMetricValue"] { font-size: 24px; font-weight: 600; }
        [data-testid="stMetricLabel"] { font-size: 14px; color: #555; }
        </style>
    """, unsafe_allow_html=True)
    
    st.title("CrystalForge AI")
    st.markdown("**ML-Accelerated DFT Energy Prediction for Materials Discovery**")
    
    MODEL_PATH = 'checkpoints\\best_model.pth'
    STRUCTURES_PATH = 'dataset\\structures.json'
    TARGETS_PATH = 'dataset\\targets.csv'
    
    try:
        with st.spinner("Loading model and dataset..."):
            model, dataset, device = load_model(MODEL_PATH, STRUCTURES_PATH, TARGETS_PATH)
            structures, targets_df = load_structures(STRUCTURES_PATH, TARGETS_PATH)
        
        st.success(f"Model loaded successfully | {len(structures)} structures available")
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Verify that model checkpoint and data files are in the correct paths")
        return
    
    st.sidebar.header("Control Panel")
    
    summary_data = []
    for i in range(len(structures)):
        summary_data.append({
            'Index': i,
            'Formula': structures[i]['formula'],
            'Material ID': structures[i]['material_id'],
            'Atoms': structures[i]['structure']['num_nodes']
        })
    
    df_summary = pd.DataFrame(summary_data)
    
    selection_method = st.sidebar.radio(
        "Selection Method",
        ["Index", "Search Formula", "Random Sample"]
    )
    
    selected_idx = 0
    
    if selection_method == "Index":
        selected_idx = st.sidebar.number_input(
            "Structure Index",
            min_value=0,
            max_value=len(structures)-1,
            value=0
        )
        
    elif selection_method == "Search Formula":
        search_term = st.sidebar.text_input("Enter formula (e.g., Li, Fe, LiFePO4):")
        if search_term:
            filtered = df_summary[df_summary['Formula'].str.contains(search_term, case=False)]
            if len(filtered) > 0:
                st.sidebar.write(f"Found {len(filtered)} matches")
                
                selected_from_list = st.sidebar.selectbox(
                    "Select structure:",
                    filtered['Index'].tolist(),
                    format_func=lambda x: f"{df_summary.iloc[x]['Formula']} ({df_summary.iloc[x]['Material ID']})"
                )
                selected_idx = selected_from_list
            else:
                st.sidebar.warning("No matches found")
        
    elif selection_method == "Random Sample":
        if st.sidebar.button("Generate Random Selection"):
            selected_idx = np.random.randint(0, len(structures))
        else:
            selected_idx = 0
    
    st.sidebar.divider()
    st.sidebar.subheader("Selected Structure")
    st.sidebar.write(f"**Index:** {selected_idx}")
    st.sidebar.write(f"**Formula:** {structures[selected_idx]['formula']}")
    st.sidebar.write(f"**Material ID:** {structures[selected_idx]['material_id']}")
    st.sidebar.write(f"**Atoms:** {structures[selected_idx]['structure']['num_nodes']}")
    
    structure_data = structures[selected_idx]
    
    with st.spinner("Computing prediction..."):
        prediction = predict_energy(model, dataset, device, selected_idx)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"Crystal Structure | {structure_data['formula']}")
        
        plotter = create_structure_mesh(structure_data)
        stpyvista(plotter, key=f"structure_{selected_idx}")
    
    with col2:
        st.subheader("Prediction Results")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("ML Predicted", f"{prediction['predicted_energy']:.4f} eV/atom")
        with col_b:
            st.metric("DFT Calculated", f"{prediction['true_energy']:.4f} eV/atom")
        
        error_pct = (prediction['error'] / abs(prediction['true_energy'])) * 100
        st.metric("Prediction Error", f"{prediction['error']:.4f} eV/atom", 
                 delta=f"{error_pct:.2f}%", delta_color="inverse")
        
        st.divider()
        
        st.subheader("Material Information")
        st.write(f"**Material ID:** {prediction['material_id']}")
        st.write(f"**Formula:** {structure_data['formula']}")
        st.write(f"**Atoms:** {structure_data['structure']['num_nodes']}")
        st.write(f"**Bonds:** {len(structure_data['structure']['edges'])}")
        
        st.divider()
        
        st.subheader("Performance Metrics")
        st.write(f"**Inference Time:** {prediction['inference_time_ms']:.2f} ms")
        st.write(f"**DFT Calculation:** ~6 hours")
        speedup = 21_600_000 / prediction['inference_time_ms']
        st.write(f"**Speedup Factor:** {speedup:,.0f}x")
        
        st.progress(min(1.0, prediction['inference_time_ms'] / 100), 
                   text=f"Inference: {prediction['inference_time_ms']:.1f}ms")
        
        st.divider()
        
        st.subheader("Quality Assessment")
        
        if prediction['error'] < 0.1:
            st.success("Excellent prediction accuracy (Error < 0.1 eV/atom)")
        elif prediction['error'] < 0.3:
            st.info("Good prediction accuracy (Error < 0.3 eV/atom)")
        elif prediction['error'] < 0.5:
            st.warning("Moderate prediction accuracy (Error < 0.5 eV/atom)")
        else:
            st.error("Low prediction accuracy (Error > 0.5 eV/atom)")
    
    st.divider()
    st.subheader("Navigation")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Previous Structure"):
            if selected_idx > 0:
                st.session_state.selected_idx = selected_idx - 1
                st.rerun()
    
    with col2:
        if st.button("Random Structure"):
            st.session_state.selected_idx = np.random.randint(0, len(structures))
            st.rerun()
    
    with col3:
        if st.button("Next Structure"):
            if selected_idx < len(structures) - 1:
                st.session_state.selected_idx = selected_idx + 1
                st.rerun()
    
    with st.expander("View Full Dataset"):
        st.dataframe(df_summary, use_container_width=True, height=400)

if __name__ == '__main__':
    main()