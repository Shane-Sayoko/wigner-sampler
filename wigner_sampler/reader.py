import os
import re
import numpy as np

class AbacusVibReader:
    """Parses ABACUS vibration analysis log to obtain frequencies and normal modes."""
    @staticmethod
    def read_vibration_log(file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Vibration log file not found: {file_path}")
            
        frequencies = []
        modes = []
        current_mode = []
        
        with open(file_path, 'r') as f:
            for line in f:
                l_lower = line.lower()
                if "frequency =" in l_lower:
                    match = re.search(r"frequency\s*=\s*([-+]?\d*\.\d+|\d+)", l_lower)
                    if match:
                        frequencies.append(float(match.group(1)))
                        if current_mode:
                            modes.append(np.array(current_mode))
                        current_mode = []
                else:
                    parts = line.split()
                    if len(parts) == 4:
                        try:
                            current_mode.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        except ValueError:
                            pass
        
        if current_mode:
            modes.append(np.array(current_mode))
            
        return np.array(frequencies), np.array(modes)
