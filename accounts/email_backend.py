import smtplib
import ssl

import certifi
from django.core.mail.backends.smtp import EmailBackend as DjangoSMTPEmailBackend
from django.core.mail.utils import DNS_NAME


class EmailBackend(DjangoSMTPEmailBackend):
    """
    SMTP backend that uses certifi's CA bundle for TLS verification.
    This avoids certificate-store issues in local virtualenv Python builds.
    """

    def open(self):
        if self.connection:
            return False

        connection_params = {"local_hostname": DNS_NAME.get_fqdn()}
        if self.timeout is not None:
            connection_params["timeout"] = self.timeout
        if self.use_ssl:
            connection_params["context"] = ssl.create_default_context(cafile=certifi.where())

        try:
            self.connection = self.connection_class(
                self.host,
                self.port,
                **connection_params,
            )

            if not self.use_ssl and self.use_tls:
                tls_context = ssl.create_default_context(cafile=certifi.where())
                self.connection.starttls(context=tls_context)
            if self.username and self.password:
                self.connection.login(self.username, self.password)
            return True
        except OSError:
            if not self.fail_silently:
                raise
        except smtplib.SMTPException:
            if not self.fail_silently:
                raise
