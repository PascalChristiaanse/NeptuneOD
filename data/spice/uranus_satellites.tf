KPL/FK

Uranian satellite name/ID mappings that are not built into the SPICE toolkit.
The ura184 SPK files carry these mappings only as a comment block, which SPICE
does not load, so they are repeated here as a real FK.

The two bodies that still carry provisional designations are 75051
(S/2023 U 1) and 75052, which ura184_part-2 carries without a name.

\begindata

   NAIF_BODY_NAME += ( 'S/2023_U_1' )
   NAIF_BODY_CODE += ( 75051 )

   NAIF_BODY_NAME += ( 'S/2023_U_2' )
   NAIF_BODY_CODE += ( 75052 )

\begintext
