
# **Problem Description**

Simulate unsteady fluid flow in a pipe.

# Inlet flow boundary condition

Time-dependent volumetric flow data is read in from the **lumen_inlet.flow** text file for the **lumen_inlet** face. The flow is converted into a **Parabolic** spatial profile.

```
<Add_BC name="lumen_inlet" > 
  <Type> Dir </Type> 
  <Time_dependence> Unsteady </Time_dependence> 
  <Temporal_values_file_path> lumen_inlet.flow</Temporal_values_file_path> 
  <Profile> Parabolic </Profile> 
  <Impose_flux> true </Impose_flux> 
</Add_BC>
```

# Random inlet fluctuations

Random velocity fluctuations can be added to the prescribed velocity of an inlet, for example to represent turbulence. They change at every time step. This case does not use them, but the test **test_pipe_velocity_fluctuations** runs it with the following block inside **Add_BC**:

```
<Velocity_fluctuations>
  <Turbulence_intensity> 0.05 </Turbulence_intensity>
  <Length_scale> 0.5 </Length_scale>
  <Time_scale> 0.01 </Time_scale>
  <Seed> 3 </Seed>
</Velocity_fluctuations>
```

- **Turbulence_intensity** (required): root mean square of a velocity component divided by the mean velocity through the face, as a fraction. The fluctuations are proportional to the local mean velocity, so they are strongest in the core and zero at the wall. They do not change the flow rate.
- **Length_scale**, **Time_scale** (default 0): distance and time over which the fluctuations are correlated. With 0, every node or every time step is independent (white noise).
- **Seed** (default 1): selects the sequence of random numbers.

The mesh must be able to carry the fluctuations away from the inlet. A fluctuation of frequency *f* in a flow of speed *u* is *u/f* long and needs about 8 elements along that length. See **VelocityFluctuations.h** for this and for the formulas.

# Outlet RCR boundary condition

An RCR boundary condition is defined for the **lumen_outlet** outlet face.

```
<Add_BC name="lumen_outlet" > 
  <Type> Neu </Type> 
  <Time_dependence> RCR </Time_dependence> 
  <RCR_values> 
    <Capacitance> 1.5e-5 </Capacitance> 
    <Distal_resistance> 1212 </Distal_resistance> 
    <Proximal_resistance> 121 </Proximal_resistance> 
     <Distal_pressure> 0 </Distal_pressure> 
    <Initial_pressure> 0 </Initial_pressure> 
  </RCR_values> 
</Add_BC>
```
