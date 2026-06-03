import unittest

from property_response_mapper import map_displayed_properties


class MapDisplayedPropertiesTests(unittest.TestCase):
    def setUp(self):
        self.property_13 = {
            "propertyId": 13,
            "propertyType": "Duplex",
            "price": 12200000,
            "area": 240,
            "rooms": 4,
            "district": "District 5",
            "imageURLs": ["duplex.png"],
        }
        self.property_22 = {
            "propertyId": 22,
            "propertyType": "Apartment",
            "price": 4800000,
            "area": 170,
            "rooms": 3,
            "district": "District 8",
            "imageURLs": ["apt.png"],
        }
        self.property_24 = {
            "propertyId": 24,
            "propertyType": "Apartment",
            "price": 3200000,
            "area": 135,
            "rooms": 3,
            "district": "R7",
            "imageURLs": ["r7.png"],
        }
        self.candidates = [self.property_13, self.property_22, self.property_24]

    def test_maps_valid_ids_to_original_property_objects(self):
        displayed = map_displayed_properties(["22", 13], self.candidates)

        self.assertEqual(displayed, [self.property_22, self.property_13])
        self.assertIs(displayed[0], self.property_22)
        self.assertIs(displayed[1], self.property_13)

    def test_deduplicates_repeated_ids_and_skips_unknown_values(self):
        displayed = map_displayed_properties(
            [22, "22", "unknown", 999, None, 24],
            self.candidates,
        )

        self.assertEqual(displayed, [self.property_22, self.property_24])

    def test_empty_or_invalid_ids_after_successful_reply_returns_empty_list(self):
        displayed = map_displayed_properties(["missing", 999], self.candidates)

        self.assertEqual(displayed, [])

    def test_none_ids_uses_fallback_properties_for_generation_failure(self):
        fallback_properties = self.candidates[:3]

        displayed = map_displayed_properties(
            None,
            self.candidates,
            fallback_properties=fallback_properties,
        )

        self.assertEqual(displayed, fallback_properties)


if __name__ == "__main__":
    unittest.main()
