from pathlib import Path
import sys
import utm
import numpy as np
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from Mesh_Structured import CoordinateType, MeshStructured

ds = xr.open_dataset(r"D:\Development\Casos\CLIMPORT\TEST\Ejemplo_01\hindcast\1_Integracion de datos (T3.1)\data_raw\20260907T1452\bathymetry.nc")
x, y, z = ds.lon.values, ds.lat.values, -ds.elevation.values[0]
x, y = np.meshgrid(x, y)
# x, y, _, _ = utm.from_latlon(np.asarray(y), np.asarray(x), force_zone_number=30, force_zone_letter='N')

mesh = MeshStructured("Main", coord_type=CoordinateType.LONLAT)
# mesh = MeshStructured("Main", coord_type=CoordinateType.UTM, utm_zone_number=30,utm_zone_letter="N",)
mesh.execute(
    x,
    y,
    z,
    # file_mesh_ini=r"D:\Development\Casos\CLIMPORT\TEST\Ejemplo_01\hindcast\4_Propagacion del oleaje (T3.2)\mesh_main.ini"
    file_mesh_ini=r"D:\Development\Casos\CLIMPORT\Ejemplo_01\hindcast\4_Propagacion del oleaje (T3.2)\mesh_main.ini"
)
# mesh.save_z(r'D:\Development\Casos\CLIMPORT\TEST\Ejemplo_01\hindcast\4_Propagacion del oleaje (T3.2)/Bathymetry_mesh_main1.dat')
mesh.plot()
