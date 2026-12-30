"""Tests for the Gaia archive query built by :mod:`orbitdet.data.gaia`.

Gaia DR4 splits the object metadata out of the observation table: ``number_mp``
and ``denomination`` live in ``gaiadr4.sso_source``, while the astrometry lives
in ``gaiadr4.sso_observation``.  ``GaiaAstrometry`` keys and sorts observations
on ``number_mp`` and names natural satellites by ``denomination``, so a query
that selects the observation table alone fails with ``KeyError: 'number_mp'``.
The query therefore has to join the metadata back in.

The archive is not contacted here: the query string is what is under test.
"""

from orbitdet.data.gaia import _archive_query

TRITON_SOURCE_ID = -4293959295


class TestMetadataJoin:
    def test_the_object_metadata_is_joined_in(self):
        # Without these two columns GaiaAstrometry cannot key or sort the rows.
        query = _archive_query(None, (TRITON_SOURCE_ID,))

        assert "src.number_mp" in query
        assert "src.denomination" in query
        assert "JOIN gaiadr4.sso_source AS src ON obs.source_id = src.source_id" in query

    def test_the_observation_columns_are_selected_whole(self):
        # The pipeline reads state vectors, scan angles and error components from
        # the observation table, so the join must not narrow the selection.
        query = _archive_query(None, (TRITON_SOURCE_ID,))

        assert "SELECT obs.*" in query
        assert "FROM gaiadr4.sso_observation AS obs" in query

class TestSelectionKeys:
    def test_source_ids_select_on_the_observation_table(self):
        # Natural satellites share MPC number 0, so they can only be selected by
        # source_id - and the observation table is where that column lives.
        query = _archive_query(None, (TRITON_SOURCE_ID,))

        assert f"WHERE obs.source_id IN ({TRITON_SOURCE_ID})" in query

    def test_mpc_numbers_select_on_the_metadata_table(self):
        # number_mp is only in sso_source, so the filter has to name that alias.
        query = _archive_query((1, 2), None)

        assert "WHERE src.number_mp IN (1, 2)" in query

    def test_several_source_ids_are_all_listed(self):
        query = _archive_query(None, (-1, -2, -3))

        assert "WHERE obs.source_id IN (-1, -2, -3)" in query
