# Circuit route, the solving part (2026-11-28): modified nodal analysis (Ho, Ruehli and Brennan 1975), numeric, DC and AC (phasors
# at one angular frequency). The page runs the same algorithm in JavaScript; this copy checks a netlist on the server (does it
# solve, do the values printed in the book come out) before the page is opened.
# A netlist element: {'name', 'type', 'n': [net, net], 'value': float (SI) or complex, 'ctrl': {...} for dependent sources}
#   resistor, capacitor, inductor, voltage_source (n[0] is +), current_source (current flows from n[0] through the source to n[1]),
#   vcvs / vccs: ctrl {'plus', 'minus'} (gain * (v_plus - v_minus)); ccvs / cccs: ctrl {'through': element name} (gain * its current,
#   in the direction n[0] -> n[1] of that element), switch (value 1 closed, 0 open), wire (a zero-ohm link)
import re
import numpy as np

PREFIX = {'T': 1e12, 'G': 1e9, 'M': 1e6, 'k': 1e3, 'K': 1e3, '': 1.0, 'm': 1e-3, 'u': 1e-6, 'μ': 1e-6, 'µ': 1e-6, 'n': 1e-9, 'p': 1e-12}


def si(text):
    """'6 kΩ' -> 6000.0, '50 μF' -> 5e-05, '2 mA' -> 0.002, '120∠60°' -> complex phasor, '-j1 Ω' -> -1j; None when no number"""
    if text is None:
        return None
    if isinstance(text, (int, float, complex)):
        return text
    s = str(text).replace(' ', '').replace('−', '-').replace('Ω', '').replace('ohm', '').replace('[', '').replace(']', '')
    m = re.match(r'^([+-]?\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)\s*([TGMkKmuμµnp]?)', s)   # 4/3 V, -6/7 V, -3/7 mA
    if m and not re.match(r'^[+-]?\d+(?:\.\d+)?/\d+(?:\.\d+)?[A-Za-z]*\(', s):
        return float(m.group(1)) / float(m.group(2)) * PREFIX[m.group(3)]
    m = re.match(r'^([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*([TGMkKmuμµnp]?)[A-Za-z]*∠([+-]?\d*\.?\d+)°?', s)
    if m:
        mag = float(m.group(1)) * PREFIX[m.group(2)]; return complex(mag * np.cos(np.radians(float(m.group(3)))), mag * np.sin(np.radians(float(m.group(3)))))
    m = re.match(r'^([+-]?)j(\d*\.?\d*)([TGMkKmuμµnp]?)', s)
    if m and (m.group(2) or not re.match(r'^[+-]?j[A-Za-z]', s)):
        v = float(m.group(2) or 1) * PREFIX[m.group(3)]; return complex(0, -v if m.group(1) == '-' else v)
    m = re.match(r'^([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*([TGMkKmuμµnp]?)', s)
    if not m:
        return None
    unit_rest = s[m.end():]
    if m.group(2) == 'm' and unit_rest[:1] == '':
        return float(m.group(1)) * 1e-3
    return float(m.group(1)) * PREFIX[m.group(2)]


