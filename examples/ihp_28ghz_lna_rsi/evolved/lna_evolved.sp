* IHP SG13G2 28 GHz SiGe Cascode LNA + On-Chip GDSII Spirals + 3D Bondwire + 4L KiCad RO4350B PCB + Palace 2.92mm Connector
.lib "$IHP_PDK_ROOT/libs.tech/ngspice/models/cornerHBT.lib" hbt_typ

* RF Ports (50 Ohm)
Vport1 p1_src 0 dc 0 ac 1 portnum 1 z0 50
Vport2 p2_src 0 dc 0 ac 0 portnum 2 z0 50

* Input Package & 4L PCB Chain: 2.92mm Palace Connector -> 4L KiCad RO4350B Launch -> 3D JEDEC Gold Bondwire
Yconn_in p1_src pcb_in_1 file="../connector_2p92mm_palace.s2p"
Ypcb_in  pcb_in_1 bw_in_1 file="pcb.s2p"
Ybw_in   bw_in_1  pad_in  file="bw.s2p"

* Input Matching Network + On-Chip TopMetal2 Base Inductor L_b
Cpad_in pad_in 0 1.000f
Cin pad_in lb_in 650.000f
Ylb lb_in b1 file="L_b.s2p"

* DC Bias Network (Forward-Active Low-Noise SiGe Cascode)
Vb1 vb1_dc 0 0.89896
Rb1 vb1_dc b1 2500
Vcc vcc_dc 0 2.40
Vb2 vb2_dc 0 1.95
Rb2 vb2_dc b2 10
Cb2 b2 0 4p

* Active IHP SG13G2 SiGe HBTs (Unmodified Foundry cornerHBT.lib via 5T Self-Heating VBIC OSDI)
Xq1 c1 b1 e1 0 npn13G2 Nx=8
Xq2 c2 b2 c1 0 npn13G2 Nx=8

* On-Chip TopMetal2 Emitter Degeneration Inductor L_e
Yle e1 0 file="L_e.s2p"

* On-Chip TopMetal2 Collector Load Inductor L_c + Broadband Stability Damping + Output Match
Ylc c2 vcc_ac file="L_c.s2p"
Cvcc vcc_ac 0 10p
Rvcc vcc_dc vcc_ac 0.5
Rdamp c2 vcc_ac 380.00
Csh_out c2 0 65.786f
Cout c2 pad_out 40.640f

* Output Package & 4L PCB Chain
Ybw_out   pad_out  pcb_out_1 file="bw.s2p"
Ypcb_out  pcb_out_1 conn_out_1 file="pcb.s2p"
Yconn_out conn_out_1 p2_src file="../connector_2p92mm_palace.s2p"

.sp lin 21 1e9 61e9 1
.end
