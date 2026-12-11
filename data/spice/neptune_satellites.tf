KPL/FK

Neptunian satellite name/ID mappings that are not built into the SPICE
toolkit.  The nep098 and nep104 SPK files carry these mappings only as a
comment block, which SPICE does not load, so they are repeated here as a real
FK.

Hippocamp (S/2004 N 1) is NAIF body 814.  The two outer satellites that still
carry provisional designations are 85051 and 85052.

\begindata

   NAIF_BODY_NAME += ( 'HIPPOCAMP' )
   NAIF_BODY_CODE += ( 814 )

   NAIF_BODY_NAME += ( 'S/2002_N_5' )
   NAIF_BODY_CODE += ( 85051 )

   NAIF_BODY_NAME += ( 'S/2021_N_1' )
   NAIF_BODY_CODE += ( 85052 )

\begintext
